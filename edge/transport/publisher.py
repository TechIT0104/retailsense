"""Edge -> cloud event transport.

Default: MQTT (lightweight, IoT standard). Kafka optional for multi-store
scale (docs/DECISIONS.md #1). All publishers share spool-on-failure behavior:
if the broker is unreachable, events are written to a local disk spool and
replayed when connectivity returns (DECISIONS #7).
"""

from __future__ import annotations

import logging

from edge.events import BaseEvent
from edge.transport.spool import DiskSpool

log = logging.getLogger(__name__)


class Publisher:
    def publish(self, event: BaseEvent) -> bool:
        raise NotImplementedError


class NoopPublisher(Publisher):
    """For tests / fully offline mode. Keeps events in memory."""

    def __init__(self):
        self.events: list[BaseEvent] = []

    def publish(self, event: BaseEvent) -> bool:
        self.events.append(event)
        return True


class MqttPublisher(Publisher):
    def __init__(self, host: str = "localhost", port: int = 1883,
                 topic_prefix: str = "retailsense", spool_dir: str = "./spool"):
        self.topic_prefix = topic_prefix
        self.spool = DiskSpool(spool_dir)
        self._client = None
        try:
            import paho.mqtt.client as mqtt
            self._client = mqtt.Client(client_id="retailsense-edge",
                                       clean_session=False)
            self._client.connect_async(host, port)
            self._client.loop_start()
        except Exception as e:  # broker down at startup is fine — spool
            log.warning("MQTT unavailable at startup (%s); spooling", e)

    def publish(self, event: BaseEvent) -> bool:
        payload = event.to_json()
        topic = f"{self.topic_prefix}/{event.store_id}/{event.event_type}"
        if self._client is not None and self._client.is_connected():
            self._replay_spool()
            info = self._client.publish(topic, payload, qos=1)
            if info.rc == 0:
                return True
        self.spool.append(topic, payload)
        return False

    def _replay_spool(self):
        for topic, payload in self.spool.drain():
            self._client.publish(topic, payload, qos=1)


class KafkaPublisher(Publisher):
    def __init__(self, bootstrap: str = "localhost:9092",
                 topic: str = "retailsense.events", spool_dir: str = "./spool"):
        from confluent_kafka import Producer
        self._producer = Producer({"bootstrap.servers": bootstrap})
        self.topic = topic
        self.spool = DiskSpool(spool_dir)

    def publish(self, event: BaseEvent) -> bool:
        try:
            self._producer.produce(self.topic, event.to_json().encode(),
                                   key=event.store_id.encode())
            self._producer.poll(0)
            return True
        except Exception:
            self.spool.append(self.topic, event.to_json())
            return False


def build_publisher(cfg) -> Publisher:
    if cfg.transport == "mqtt":
        return MqttPublisher(cfg.mqtt_host, cfg.mqtt_port,
                             cfg.mqtt_topic_prefix, cfg.spool_dir)
    if cfg.transport == "kafka":
        return KafkaPublisher(spool_dir=cfg.spool_dir)
    return NoopPublisher()
