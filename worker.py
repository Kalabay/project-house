import json
import logging
import os

from confluent_kafka import Consumer
from psycopg2.extras import Json

from store import TOPIC, database


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("writer")


def main():
    consumer = Consumer({"bootstrap.servers": os.environ["KAFKA_SERVER"], "group.id": "flat-nightly-results",
                         "enable.auto.commit": False, "auto.offset.reset": "earliest",
                         "session.timeout.ms": 10000, "heartbeat.interval.ms": 3000})
    consumer.subscribe([TOPIC])
    try:
        while True:
            message = consumer.poll(1)
            if message is None:
                continue
            if message.error():
                log.warning("%s",message.error())
                continue
            event = json.loads(message.value())
            with database() as cursor:
                cursor.execute("""INSERT INTO results(listing_id,revision,batch_id,event) VALUES (%s,%s,%s,%s)
                                  ON CONFLICT (listing_id,revision) DO NOTHING""",
                               (event["id"],event["revision"],event["run"],Json(event)))
            consumer.commit(message=message, asynchronous=False)
            log.info("батч %s: сохранено %s:%s", event["run"],event["id"],event["revision"])
    finally:
        consumer.close()


if __name__ == "__main__":
    main()