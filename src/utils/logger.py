import os
import sys
import logging
from logging.handlers import RotatingFileHandler

def setup_logger(name: str = "ClinicalMind", log_file: str = "logs/clinicalmind.log", level: int = logging.INFO) -> logging.Logger:
    """
    Sets up a structured logger with console and rotating file handlers.
    
    Args:
        name (str): Name of the logger.
        log_file (str): File path for writing log output.
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    
    # If logger already has handlers, don't duplicate them
    if logger.handlers:
        return logger
        
    logger.setLevel(level)
    
    # Format for logs: Timestamp | Level | Filename:Line | Message
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # 1. Console Handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)
    
    # 2. Rotating File Handler
    try:
        # Create log directory if it doesn't exist
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
            
        # Rotate logs: Max size 10MB, keep up to 5 backup files
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.warning(f"Failed to initialize rotating file handler: {e}. Logging to console only.")
        
    return logger

# Convenience function to retrieve the configured logger
def get_logger(name: str = "ClinicalMind") -> logging.Logger:
    return logging.getLogger(name)

# Initialize project-wide root logger on import
logger = setup_logger()
