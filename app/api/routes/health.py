from fastapi import APIRouter
from datetime import datetime

router = APIRouter()

@router.get("/health")
async def health():
    return {"status": "healthy", "service": "NLP Analytics Dashboard", "version": "1.0.0", "timestamp": datetime.utcnow().isoformat()}
