"""Model discovery and constrained, server-owned Hugging Face downloads."""

import asyncio
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import httpx

from models.backends import pack_info

SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
MAGIC = {".gguf": b"GGUF", ".basalt": b"BASALTMF"}


def catalog(root):
    rows = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".") and not (Path(folder) / d).is_symlink()
        ]
        for name in sorted(files):
            p = Path(folder) / name
            ext = p.suffix.lower()
            if ext not in MAGIC or name.lower().startswith(
                ("mmproj", ".", "projector")
            ):
                continue
            shard = SHARD.search(name)
            parts = [p]
            if shard:
                if shard[1] != "00001" or not 1 <= int(shard[2]) <= 1024:
                    continue
                parts = [
                    p.with_name(
                        name[: shard.start(1)] + f"{n:05}" + name[shard.end(1) :]
                    )
                    for n in range(1, int(shard[2]) + 1)
                ]
            if not all(part.is_file() and not part.is_symlink() for part in parts):
                continue
            arch, engines = pack_info(p) if ext == ".basalt" else (None, ("llama.cpp",))
            rows.append(
                dict(
                    path=p.relative_to(root).as_posix(),
                    size=sum(part.stat().st_size for part in parts),
                    engine="basalt" if ext == ".basalt" else "llama.cpp",
                    parts=len(parts),
                    engines=list(engines),
                    architecture=arch,
                )
            )
    return sorted(rows, key=lambda row: row["path"].lower())


def source(link):
    u = urlsplit(link.strip())
    parts = unquote(u.path).split("/")[1:]
    if (
        u.scheme != "https"
        or u.netloc != "huggingface.co"
        or len(parts) < 5
        or parts[2] not in ("blob", "resolve")
        or any(
            not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_. +()-]{0,199}", p)
            for p in parts
        )
        or Path(parts[-1]).suffix.lower() not in MAGIC
        or len(parts) > 20
    ):
        raise ValueError(
            "Paste a huggingface.co file link containing /blob/ or /resolve/ and ending in .gguf or .basalt."
        )
    parts[2] = "resolve"
    return "https://huggingface.co/" + quote("/".join(parts)), Path(
        *parts[:2], *parts[3:]
    )


def inherit_owner(path):
    # Docker runs as root. Give the host library owner access to new private files.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        parent = path.parent.stat()
        os.chown(path, parent.st_uid, parent.st_gid, follow_symlinks=False)


def checked_directory(root, relative):
    folder = root
    for part in ("downloads", *relative.parent.parts):
        folder = folder / part
        if folder.is_symlink():
            raise ValueError("Download paths cannot contain symbolic links.")
        if not folder.exists():
            folder.mkdir(exist_ok=True)
            inherit_owner(folder)
    return folder / relative.name


class Downloads:
    def __init__(self, root, log):
        self.root = root
        self.log = log
        self.jobs = {}
        self.tasks = {}
        self.slot = asyncio.Lock()

    def queue(self, link):
        url, relative = source(link)
        dest = checked_directory(self.root, relative)
        name = relative.as_posix()
        if name in self.tasks or dest.exists() or dest.is_symlink():
            raise ValueError("Already queued or present on disk.")
        if len(self.tasks) >= 12:
            raise ValueError("Download queue is full.")
        if len(self.jobs) >= 50:
            self.jobs.pop(next(key for key in self.jobs if key not in self.tasks))
        job = self.jobs[name] = dict(name=name, status="Queued", received=0, total=None)
        self.tasks[name] = asyncio.create_task(self.run(url, dest, job))

        def finished(task):
            self.tasks.pop(name, None)
            if task.cancelled():
                job["status"] = "Cancelled"

        self.tasks[name].add_done_callback(finished)
        self.log("Queued " + name)
        return job

    async def run(self, url, dest, job):
        try:
            async with (
                self.slot,
                httpx.AsyncClient(
                    timeout=httpx.Timeout(90, connect=15),
                    transport=httpx.AsyncHTTPTransport(retries=2),
                    trust_env=False,
                ) as client,
            ):
                job["status"] = "Downloading"
                await self.transfer(client, url, dest, job)
                job["status"] = "Complete"
        except asyncio.CancelledError:
            job["status"] = "Cancelled"
            raise
        except (httpx.HTTPError, OSError, ValueError) as e:
            job["status"] = "Failed"
            job["error"] = (
                str(e)
                if isinstance(e, ValueError)
                else (getattr(e, "strerror", None) or type(e).__name__)
            )
        finally:
            self.log(job["status"] + " " + job["name"] + " " + job.get("error", ""))

    async def transfer(self, client, url, dest, job):
        expected = None
        for _ in range(6):
            parsed = urlsplit(url)
            host = parsed.hostname or ""
            if (
                parsed.scheme != "https"
                or parsed.username
                or parsed.port not in (443, None)
                or not (
                    host == "huggingface.co"
                    or host.endswith((".hf.co", ".huggingface.co"))
                )
            ):
                raise ValueError("Untrusted download redirect.")
            headers = {"Accept-Encoding": "identity"}
            if host == "huggingface.co" and os.getenv("HF_TOKEN"):
                headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
            async with client.stream("GET", url, headers=headers) as response:
                if response.is_redirect:
                    if host == "huggingface.co":
                        expected = (
                            response.headers.get("x-linked-etag", "").strip('"')
                            or expected
                        )
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                if response.status_code != 200:
                    raise ValueError(
                        f"Hugging Face returned HTTP {response.status_code}. Check the file link and access."
                    )
                total = int(response.headers.get("content-length", 0))
                job["total"] = total or None
                if total > shutil.disk_usage(dest.parent).free - 256 * 1024**2:
                    raise ValueError("Insufficient disk space.")
                digest = hashlib.sha256()
                magic = MAGIC[dest.suffix.lower()]
                tmp = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=dest.parent, suffix=".part", delete=False
                    ) as out:
                        tmp = Path(out.name)
                        async for chunk in response.aiter_bytes(1024 * 1024):
                            if not job["received"] and not chunk.startswith(magic):
                                raise ValueError(
                                    "File header does not match the model format."
                                )
                            if (
                                job["received"] % (64 * 1024**2) == 0
                                and shutil.disk_usage(dest.parent).free < 320 * 1024**2
                            ):
                                raise ValueError("Insufficient disk space.")
                            digest.update(chunk)
                            await asyncio.to_thread(out.write, chunk)
                            job["received"] += len(chunk)
                    if not job["received"] or (total and job["received"] != total):
                        raise ValueError("Incomplete download.")
                    if (
                        expected
                        and re.fullmatch("[0-9a-f]{64}", expected)
                        and digest.hexdigest() != expected
                    ):
                        raise ValueError("Download checksum mismatch.")
                    inherit_owner(tmp)
                    os.link(tmp, dest)
                    return
                finally:
                    if tmp:
                        tmp.unlink(missing_ok=True)
        raise ValueError("Too many redirects.")

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
