import os
import logging
from src.utils.logger import setup_logger, get_logger

def test_logger_initialization(tmp_path):
    # Setup log file in temporary pytest directory
    log_file = tmp_path / "test_run.log"
    
    # Configure custom test logger
    logger = setup_logger(name="TestLogger", log_file=str(log_file), level=logging.DEBUG)
    
    # Assert logger levels and handlers
    assert logger.name == "TestLogger"
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) >= 2  # Stream + RotatingFile
    
    # Write a test log
    test_message = "Verifying test log message output."
    logger.info(test_message)
    
    # Assert log file got written and contains the message
    assert os.path.exists(str(log_file))
    with open(str(log_file), "r", encoding="utf-8") as f:
        log_content = f.read()
        assert test_message in log_content
