import os
import sys
import pytest
from unittest.mock import MagicMock, patch
from types import ModuleType

# Setup a mock wandb module in sys.modules to prevent import errors during test
class MockWandb(ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.Table = MagicMock(return_value="mock_table")
        self.init = MagicMock()
        self.sweep = MagicMock(return_value="mock_sweep_id")
        self.agent = MagicMock()
        self.login = MagicMock()
        self.log = MagicMock()

mock_wandb_module = MockWandb()
sys.modules["wandb"] = mock_wandb_module


def test_wandb_sweep_logger_disabled():
    """Verifies WandBSweepLogger behaves as a no-op when W&B is not installed."""
    with patch("src.training.wandb_integration.WANDB_AVAILABLE", False):
        from src.training.wandb_integration import WandBSweepLogger
        logger = WandBSweepLogger()
        assert not logger.enabled
        
        # Methods should run without crashing
        logger.log_optuna_study_to_wandb(MagicMock(), "test_ds", "xgboost")
        logger.generate_summary_dashboard(["test_ds"], ["xgboost"])


def test_wandb_sweep_logger_enabled():
    """Verifies config generation, replaying Optuna trials, and dashboard logging when enabled."""
    with patch("src.training.wandb_integration.WANDB_AVAILABLE", True), \
         patch("src.training.wandb_integration.wandb", mock_wandb_module):
        
        from src.training.wandb_integration import WandBSweepLogger
        logger = WandBSweepLogger()
        assert logger.enabled
        
        # Test config generation
        config = logger.create_sweep_config("xgboost", "test_pima")
        assert config["method"] == "bayes"
        assert "n_estimators" in config["parameters"]
        assert config["metric"]["name"] == "val_auc"

        config_kaggle = logger.create_sweep_config("xgboost", "kaggle_symptom")
        assert config_kaggle["metric"]["name"] == "val_f1"
        
        # Test replaying Optuna study trials
        study = MagicMock()
        trial1 = MagicMock()
        trial1.number = 0
        trial1.value = 0.85
        trial1.params = {"n_estimators": 100}
        trial1.state = "COMPLETE"
        study.trials = [trial1]
        
        logger.log_optuna_study_to_wandb(study, "test_ds", "xgboost")
        assert mock_wandb_module.init.called
        assert mock_wandb_module.log.called

        # Test dashboard summary Table creation
        mock_wandb_module.init.reset_mock()
        mock_wandb_module.log.reset_mock()
        
        with patch("optuna.load_study") as mock_load:
            mock_study = MagicMock()
            mock_study.best_value = 0.92
            mock_study.best_params = {"n_estimators": 200}
            mock_load.return_value = mock_study
            
            logger.generate_summary_dashboard(["test_ds"], ["xgboost"])
            assert mock_wandb_module.init.called
            assert mock_wandb_module.log.called
