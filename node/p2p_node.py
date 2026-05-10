"""PoWM node di atas py-libp2p.

Satu node =
 - libp2p host (TCP)
 - gossipsub topik "powm/heartbeat" (validator mengumumkan kehadiran + stake)
 - gossipsub topik "powm/block"     (leader mengumumkan block)
 - round timer deterministik: tiap SLOT detik, tiap node
   menghitung W lokal lalu memilih leader yang sama (VRF seeded).

Karena tiap node melihat himpunan peer yang sama (via heartbeat), mereka
akan konvergen ke himpunan weights yang identik -> leader identik
tanpa konsensus eksplisit untuk pemilihan (pemilihan bersifat deterministik
dari (seed ronde, heartbeat set)).

Penggunaan (per "VM" / proses):
    python -m node.p2p_node --port 9001 --id v1 --stake 1500
    python -m node.p2p_node --port 9002 --id v2 --stake 800 --bootstrap /ip4/127.0.0.1/tcp/9001/p2p/<PEER_ID>
"""

from __future__ import annotations

import argparse
import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import Any

import trio
import multiaddr
from libp2p import new_host
from libp2p.crypto.secp256k1 import create_new_key_pair
from libp2p.peer.peerinfo import info_from_p2p_addr
from libp2p.pubsub.pubsub import Pubsub
from libp2p.pubsub.gossipsub import GossipSub

from powm import ScoringWeights, WeightedLeaderSelector, compute_composite_scores
from powm.reputation import ReputationTracker


TOPIC_HEARTBEAT = "powm/heartbeat"
TOPIC_BLOCK = "powm/block"
SLOT_SEC = 2.0
WINDOW_SIZE = 20  # heartbeat sliding window


@dataclass
class PeerState:
    stake: float = 0.0
    heartbeats: list[int] = field(default_factory=list)
    last_hb_time: float = 0.0
    latency_ms: float = 50.0

    def hb(self, present: int) -> None:
        self.heartbeats.append(present)
        if len(self.heartbeats) > WINDOW_SIZE:
            self.heartbeats.pop(0)

    @property
    def uptime(self) -> float:
        if not self.heartbeats:
            return 1.0
        return sum(self.heartbeats) / len(self.heartbeats)


@dataclass
class NodeConfig:
    node_id: str
    port: int
    stake: float
    bootstrap: list[str]
    weights: ScoringWeights = field(default_factory=ScoringWeights)


class PowmNode:
    def __init__(self, cfg: NodeConfig):
        self.cfg = cfg
        self.peers: dict[str, PeerState] = {
            cfg.node_id: PeerState(stake=cfg.stake)
        }
        self.reputation = ReputationTracker()
        self.reputation.ensure(cfg.node_id)
        self.selector = WeightedLeaderSelector(seed=b"powm-net")
        self.round_idx = 0
        self.host = None
        self.pubsub: Pubsub | None = None
        self.hb_topic = None
        self.block_topic = None

    # ---------------------- network lifecycle ----------------------
    async def run(self) -> None:
        key = create_new_key_pair()
        self.host = new_host(key_pair=key)
        listen = multiaddr.Multiaddr(f"/ip4/0.0.0.0/tcp/{self.cfg.port}")
        async with self.host.run(listen_addrs=[listen]):
            gsub = GossipSub(protocols=["/meshsub/1.0.0"], degree=6,
                             degree_low=4, degree_high=8, time_to_live=30)
            self.pubsub = Pubsub(self.host, gsub)
            async with trio.open_nursery() as nursery:
                nursery.start_soon(self.pubsub.run)
                # connect bootstrap
                for addr in self.cfg.bootstrap:
                    try:
                        info = info_from_p2p_addr(multiaddr.Multiaddr(addr))
                        await self.host.connect(info)
                        print(f"[{self.cfg.node_id}] connected to {addr}")
                    except Exception as e:
                        print(f"[{self.cfg.node_id}] bootstrap fail {addr}: {e}")

                self.hb_topic = await self.pubsub.subscribe(TOPIC_HEARTBEAT)
                self.block_topic = await self.pubsub.subscribe(TOPIC_BLOCK)

                pid = self.host.get_id().pretty()
                print(f"[{self.cfg.node_id}] listening on "
                      f"/ip4/127.0.0.1/tcp/{self.cfg.port}/p2p/{pid}")

                nursery.start_soon(self._heartbeat_loop)
                nursery.start_soon(self._consume_heartbeats)
                nursery.start_soon(self._consume_blocks)
                nursery.start_soon(self._round_loop)

    # ---------------------- loops ----------------------
    async def _heartbeat_loop(self) -> None:
        while True:
            msg = {
                "id": self.cfg.node_id,
                "stake": self.cfg.stake,
                "ts": time.time(),
            }
            await self.pubsub.publish(TOPIC_HEARTBEAT,
                                      json.dumps(msg).encode())
            await trio.sleep(SLOT_SEC / 2)

    async def _consume_heartbeats(self) -> None:
        while True:
            data = await self.hb_topic.get()
            try:
                msg = json.loads(data.data.decode())
            except Exception:
                continue
            pid = msg["id"]
            now = time.time()
            ps = self.peers.setdefault(pid, PeerState())
            ps.stake = float(msg["stake"])
            if ps.last_hb_time:
                # latency proxy: interval - expected
                rtt = max(1.0, (now - ps.last_hb_time - SLOT_SEC / 2) * 1000)
                ps.latency_ms = 0.7 * ps.latency_ms + 0.3 * rtt
            ps.hb(1)
            ps.last_hb_time = now
            self.reputation.ensure(pid)

    async def _consume_blocks(self) -> None:
        while True:
            data = await self.block_topic.get()
            try:
                blk = json.loads(data.data.decode())
            except Exception:
                continue
            leader = blk["leader"]
            self.reputation.on_valid_block(leader)
            print(f"[{self.cfg.node_id}] block#{blk['round']} "
                  f"by {leader} payload={blk['payload'][:12]}...")

    async def _round_loop(self) -> None:
        await trio.sleep(SLOT_SEC * 2)  # warm-up heartbeats
        while True:
            self.round_idx += 1
            # mark miss untuk peer yang >2 slot tidak kirim HB
            now = time.time()
            for pid, ps in self.peers.items():
                if pid == self.cfg.node_id:
                    ps.hb(1)
                elif now - ps.last_hb_time > SLOT_SEC * 2:
                    ps.hb(0)
            ids = sorted(self.peers.keys())
            stakes = [self.peers[i].stake for i in ids]
            reps = [self.reputation.get(i) for i in ids]
            ups = [self.peers[i].uptime for i in ids]
            lats = [self.peers[i].latency_ms for i in ids]
            W = compute_composite_scores(stakes, reps, ups, lats,
                                         weights=self.cfg.weights)
            leader = self.selector.select(ids, W, self.round_idx)
            if leader == self.cfg.node_id:
                payload = hashlib.sha256(
                    f"{self.cfg.node_id}-{self.round_idx}".encode()
                ).hexdigest()
                blk = {"round": self.round_idx, "leader": leader,
                       "payload": payload, "ts": now}
                await self.pubsub.publish(TOPIC_BLOCK,
                                          json.dumps(blk).encode())
                print(f"[{self.cfg.node_id}] I AM LEADER round {self.round_idx}")
            await trio.sleep(SLOT_SEC)


def parse_args() -> NodeConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--stake", type=float, default=1000.0)
    p.add_argument("--bootstrap", action="append", default=[])
    a = p.parse_args()
    return NodeConfig(node_id=a.id, port=a.port, stake=a.stake,
                      bootstrap=a.bootstrap)


def main() -> None:
    cfg = parse_args()
    node = PowmNode(cfg)
    trio.run(node.run)


if __name__ == "__main__":
    main()
