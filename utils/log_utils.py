import ray
# from loguru import logger
@ray.remote(num_cpus=0.1)
class LogActor:
    def __init__(self, log_path: str):
        from loguru import logger
        logger.add(log_path, level="DEBUG", rotation="10 MB", enqueue=True)
        self.logger=logger
        self.usage_history = [] # 新增：存储统计记录
        
    def log_error(self, message: str):
        self.logger.error(message)
    def log_info(self, message: str):
        self.logger.info(message)
    def log_debug(self, message: str):
        self.logger.debug(message)
    def log_warning(self, message: str):
        self.logger.warning(message)
    def log_success(self, message: str):
        self.logger.success(message)

    def record_usage(self, usage_data: dict): # 新增
        self.usage_history.append(usage_data)

    def get_usage_history(self): # 新增
        return self.usage_history

        
def remote_log(actor, level, msg):
    if actor:
        actor.log.remote(level, msg)
def remote_log_warning(actor, msg):
    if actor:
        actor.log_warning.remote(msg)
def remote_log_debug(actor, msg):
    if actor:
        actor.log_debug.remote(msg)
def remote_log_success(actor, msg):
    if actor:
        actor.log_success.remote(msg)
def remote_log_error(actor, msg):
    if actor:
        actor.log_error.remote(msg)
        
def remote_log_info(actor, msg):
    if actor:
        actor.log_info.remote(msg)

def remote_record_usage(actor, usage_data): # 新增
    if actor:
        actor.record_usage.remote(usage_data)