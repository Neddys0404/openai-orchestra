from fastapi import APIRouter, HTTPException
from managers.model_manager import model_manager

router = APIRouter()

@router.get("")
async def health_check():
    return {"status": "healthy", "version": "1.0.0", **model_manager.health()}

@router.get("/metrics")
async def metrics():
    state = model_manager.health()
    return {"requests_total": state["requests"], "uptime_seconds": state["uptime_seconds"]}

@router.get("/readiness")
async def readiness_check():
    # Check image backend readiness
    try:
        # Import lazily to avoid circular imports at module load time.
        from tools.image_tools import ImageGenerator
        image_generator = ImageGenerator(model_manager.config.get("image_generation", {}))
        image_generator.validate_configuration()
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail=f"Image backend not ready: {exc}")

    return {"status": "ready"}
