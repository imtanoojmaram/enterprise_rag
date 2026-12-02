import logging

from pathlib import Path

def setup_logging():
    log_dir = Path("outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level = logging.WARNING,
        format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers =[
            # logging.StreamHandler(),
            logging.FileHandler(
                log_dir / "rag.log",
                mode = "w",
                encoding="utf-8"
            )
        ],
        force = True
    )

logger = logging.getLogger("rag").setLevel(logging.DEBUG)
