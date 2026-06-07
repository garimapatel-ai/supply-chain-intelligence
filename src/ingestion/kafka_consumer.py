"""
Kafka Consumer — real-time ingestion of supply chain events from ERP, IoT, and supplier feeds.
"""

import json
import logging
import time
from typing import Callable, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EventType(Enum):
    ORDER = "order"
    SHIPMENT = "shipment"
    INVENTORY = "inventory"
    SENSOR = "sensor"
    SUPPLIER = "supplier"
    DISRUPTION = "disruption"


@dataclass
class SupplyChainEvent:
    event_id: str
    event_type: EventType
    timestamp: str
    source: str
    payload: Dict
    partition: int = 0
    offset: int = 0


@dataclass
class ConsumerStats:
    topic: str
    messages_consumed: int = 0
    errors: int = 0
    last_offset: int = 0
    avg_latency_ms: float = 0.0


class KafkaConsumerSimulator:
    """
    Simulates Kafka consumer for supply chain event streams.
    In production: replace with confluent_kafka.Consumer.
    """

    TOPICS = {
        'orders': EventType.ORDER,
        'shipments': EventType.SHIPMENT,
        'inventory': EventType.INVENTORY,
        'iot-sensors': EventType.SENSOR,
        'supplier-updates': EventType.SUPPLIER,
        'disruption-alerts': EventType.DISRUPTION,
    }

    def __init__(self, bootstrap_servers: str = 'localhost:9092',
                 group_id: str = 'supply-chain-consumer',
                 topics: Optional[List[str]] = None):
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self.topics = topics or list(self.TOPICS.keys())
        self.stats = {t: ConsumerStats(t) for t in self.topics}
        self._offset = 0
        logger.info(f"Kafka consumer initialized — topics: {self.topics}")

    def consume(self, n_messages: int = 100, timeout_ms: int = 1000) -> List[SupplyChainEvent]:
        """Consume a batch of messages from subscribed topics."""
        events = []
        for i in range(n_messages):
            topic = self.topics[i % len(self.topics)]
            event = self._generate_event(topic, self._offset + i)
            events.append(event)
            self.stats[topic].messages_consumed += 1
            self.stats[topic].last_offset = event.offset

        self._offset += n_messages
        logger.info(f"Consumed {len(events)} events across {len(self.topics)} topics")
        return events

    def stream(self, handler: Callable[[SupplyChainEvent], None],
               n_batches: int = 5, batch_size: int = 20):
        """Stream events and apply handler function to each."""
        logger.info(f"Starting stream — {n_batches} batches × {batch_size} events")
        for batch_num in range(n_batches):
            events = self.consume(batch_size)
            for event in events:
                try:
                    handler(event)
                except Exception as e:
                    self.stats[event.event_type.value if hasattr(event.event_type, 'value') else 'unknown'].errors += 1
                    logger.error(f"Handler error: {e}")
            logger.info(f"Batch {batch_num+1}/{n_batches} processed")

    def _generate_event(self, topic: str, offset: int) -> SupplyChainEvent:
        import numpy as np
        event_type = self.TOPICS.get(topic, EventType.ORDER)
        payloads = {
            EventType.ORDER: {
                'order_id': f'ORD-{offset:06d}',
                'product_id': f'PROD-{np.random.randint(1, 500):04d}',
                'quantity': int(np.random.randint(1, 1000)),
                'unit_price': round(np.random.uniform(5, 500), 2),
                'customer_region': np.random.choice(['NA', 'EU', 'APAC', 'LATAM']),
                'priority': np.random.choice(['standard', 'express', 'critical'], p=[0.7, 0.2, 0.1]),
            },
            EventType.SHIPMENT: {
                'shipment_id': f'SHP-{offset:06d}',
                'origin': np.random.choice(['Shanghai', 'Rotterdam', 'LA', 'Mumbai']),
                'destination': np.random.choice(['Chicago', 'Frankfurt', 'Tokyo', 'NYC']),
                'status': np.random.choice(['in_transit', 'delayed', 'delivered', 'held']),
                'delay_days': int(np.random.choice([0, 0, 0, 1, 2, 5, 10], p=[0.5, 0.15, 0.1, 0.1, 0.07, 0.05, 0.03])),
                'carrier': np.random.choice(['DHL', 'FedEx', 'Maersk', 'MSC']),
            },
            EventType.DISRUPTION: {
                'disruption_id': f'DIS-{offset:06d}',
                'type': np.random.choice(['weather', 'geopolitical', 'supplier_failure', 'port_congestion']),
                'severity': np.random.choice(['low', 'medium', 'high', 'critical'], p=[0.4, 0.3, 0.2, 0.1]),
                'affected_region': np.random.choice(['Asia-Pacific', 'Europe', 'Americas']),
                'estimated_impact_days': int(np.random.randint(1, 30)),
            },
        }
        payload = payloads.get(event_type, {'data': f'event_{offset}'})
        return SupplyChainEvent(
            event_id=f'EVT-{offset:08d}',
            event_type=event_type,
            timestamp=datetime.now().isoformat(),
            source=topic,
            payload=payload,
            partition=offset % 8,
            offset=offset
        )

    def get_stats(self) -> Dict:
        return {
            t: {'consumed': s.messages_consumed, 'errors': s.errors, 'last_offset': s.last_offset}
            for t, s in self.stats.items()
        }


if __name__ == '__main__':
    consumer = KafkaConsumerSimulator()

    def process_event(event: SupplyChainEvent):
        if event.event_type == EventType.DISRUPTION:
            severity = event.payload.get('severity', 'unknown')
            logger.warning(f"DISRUPTION: {event.payload.get('type')} — severity: {severity}")

    consumer.stream(process_event, n_batches=3, batch_size=20)
    print(f"\nConsumer stats: {json.dumps(consumer.get_stats(), indent=2)}")
