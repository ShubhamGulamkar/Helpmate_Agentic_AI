
import json
import logging
from datetime import datetime, timezone

from .config import TRACE

log = logging.getLogger("helpmate")


class Tracer:

    def __init__(self):
        TRACE.parent.mkdir(parents=True, exist_ok=True)
        self.events = []

    def emit(self, event, **data):

        item = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **data
        }

        self.events.append(item)

        with TRACE.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(item, default=str) + "\n"
            )

        log.debug("TRACE %s", item)

        return item



# import json,logging
# from datetime import datetime,timezone
# from .config import TRACE
# log=logging.getLogger("helpmate")
# class Tracer:
#  def __init__(self):
#   TRACE.parent.mkdir(parents=True,exist_ok=True); self.events=[]
#  def emit(self,event,**data):
#   item={"ts":datetime.now(timezone.utc).isoformat(),"event":event,**data}
#   self.events.append(item)
#   with TRACE.open("a",encoding="utf8") as f:f.write(json.dumps(item,default=str)+"\\n")
#   log.debug("TRACE %s",item)
