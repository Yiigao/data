# logger_config.py
import logging
import logging.config
import os
from pathlib import Path


def setup_logging(
        log_level=logging.INFO,
        log_file='app.log',
        error_log_file='errors.log',
        max_file_size=10 * 1024 * 1024,  # 10MB
        backup_count=5
):
    """配置项目全局日志"""

    # 创建日志目录
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)

    log_file_path = log_dir / log_file
    error_log_file_path = log_dir / error_log_file

    # 日志配置字典
    LOGGING_CONFIG = {
        'version': 1,
        'disable_existing_loggers': False,

        'formatters': {
            'standard': {
                'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S'
            },
            'detailed': {
                'format': '%(asctime)s [%(levelname)s] %(name)s:%(lineno)d - %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S'
            },
        },

        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': log_level,
                'formatter': 'standard',
                'stream': 'ext://sys.stdout'
            },
            'file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': logging.DEBUG,
                'formatter': 'detailed',
                'filename': str(log_file_path),
                'maxBytes': max_file_size,
                'backupCount': backup_count,
                'encoding': 'utf-8'
            },
            'error_file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': logging.ERROR,
                'formatter': 'detailed',
                'filename': str(error_log_file_path),
                'maxBytes': max_file_size,
                'backupCount': backup_count,
                'encoding': 'utf-8'
            },
        },

        'loggers': {
            '': {  # root logger
                'level': logging.DEBUG,
                'handlers': ['console', 'file', 'error_file'],
                'propagate': False
            },
            'my_project': {
                'level': log_level,
                'handlers': ['console', 'file'],
                'propagate': False
            },
            'third_party': {
                'level': logging.WARNING,
                'handlers': ['console', 'file'],
                'propagate': False
            }
        }
    }

    logging.config.dictConfig(LOGGING_CONFIG)


def get_logger(name=None):
    """获取logger实例"""
    return logging.getLogger(name)