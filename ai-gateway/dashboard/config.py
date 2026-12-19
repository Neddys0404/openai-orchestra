"""Write only disk-backed settings. Environment credentials never enter the document."""

import os
from copy import deepcopy

import yaml


def document(manager):
    return yaml.safe_load(manager.config_source) or {}


def save(manager, data):
    """Caller holds request admission. Preserve the inode of Docker file mounts."""
    before = manager.config_source
    prior = document(manager)
    if prior == data:
        return
    # Keep untouched top-level sections (including comments and quoting) verbatim.
    nodes = yaml.compose(before)
    if nodes and not nodes.flow_style and all(k.value in data for k, v in nodes.value):
        after = before
        for key, value in reversed(nodes.value):
            name = key.value
            if data[name] != prior[name]:
                block = yaml.safe_dump(
                    {name: data[name]}, sort_keys=False, allow_unicode=True
                ).rstrip()
                end = value.end_mark.index
                tail = before[:end].rstrip()
                after = after[: key.start_mark.index] + block + after[len(tail) :]
        for name in data.keys() - prior.keys():
            after += "\n" + yaml.safe_dump(
                {name: data[name]}, sort_keys=False, allow_unicode=True
            )
    else:
        after = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    if yaml.safe_load(after) != data:
        raise ValueError("Cannot safely update this YAML document.")
    with manager.config_path.open("r+", encoding="utf-8") as file:
        if file.read() != before:
            raise ValueError(
                "Configuration changed on disk. Restart the gateway before saving."
            )

        def write(text):
            file.seek(0)
            file.write(text)
            file.truncate()
            file.flush()
            os.fsync(file.fileno())

        try:
            write(after)
        except OSError:
            write(before)
            raise
    manager.config_source = after
    # Preserve live references used by the router and image generator.
    for key in data:
        if prior.get(key) == data[key]:
            continue
        if key == "gateway":
            manager.config[key]["classifier_model"] = data[key]["classifier_model"]
        elif isinstance(manager.config.get(key), dict) and isinstance(data[key], dict):
            manager.config[key].clear()
            manager.config[key].update(deepcopy(data[key]))
        else:
            manager.config[key] = deepcopy(data[key])
