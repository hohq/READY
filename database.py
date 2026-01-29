import os
import datetime
from collections import defaultdict
from threading import Lock
import time
import pandas as pd

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
class IndividualRecorder:
    def __init__(self, record_dir: str = f"output/{timestamp}/individual_records"):
        self.record_dir = record_dir
        os.makedirs(self.record_dir, exist_ok=True)
        self._lock = Lock()
        self._buffers = defaultdict(list)
        # self.config

    def add(
        self,
        epoch: int,
        metabbo_algorithm: str,
        operator: str,
        individuals,
        status: str = "generated",
    ):
        if not individuals:
            return
        timestamp_str = datetime.datetime.now().isoformat()
        rows = []

        for ind in individuals:
            parent_id = None
            if hasattr(ind, "ancestors") and ind.ancestors:
                parent_id = ind.ancestors[-1].get("id")

            rows.append(
                {
                    "epoch": epoch,
                    "individual_id": getattr(ind, "id", None), 
                    "parent_id": parent_id,                    
                    "problem": metabbo_algorithm,
                    "operator": operator,
                    "status": status,
                    "fitness": getattr(ind, "fitness", None),
                    "thought": getattr(ind, "thought", None),
                    "reward_code": getattr(ind, "reward_code", None),
                    "created_at": timestamp_str,
                }
            )
        with self._lock:
            self._buffers[epoch].extend(rows)

    def flush(self, epoch: int):
        with self._lock:
            rows = self._buffers.pop(epoch, [])
        if not rows:
            return None
        df = pd.DataFrame(rows)
        path = os.path.join(self.record_dir, f"{timestamp}_epoch_{epoch:03d}.json")
        df.to_json(path, lines=False)
        return path