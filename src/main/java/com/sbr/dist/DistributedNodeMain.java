package com.sbr.dist;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.nio.file.Path;
import java.util.List;

/**
 * Standalone entry point for running a single distributed partition node as its own OS process.
 * Usage: DistributedNodeMain <nodeId> <partitionId> <listenPort> <peerPort> <manifestDir> [--send-demo]
 */
public final class DistributedNodeMain {
    public static void main(String[] args) throws Exception {
        if (args.length < 5) {
            System.err.println("Usage: DistributedNodeMain <nodeId> <partitionId> <listenPort> <peerPort> <manifestDir> [--send-demo]");
            System.exit(1);
        }
        String nodeId = args[0];
        int partitionId = Integer.parseInt(args[1]);
        int listenPort = Integer.parseInt(args[2]);
        int peerPort = Integer.parseInt(args[3]);
        Path manifestDir = Path.of(args[4]);
        boolean sendDemo = args.length > 5 && "--send-demo".equals(args[5]);

        try (DistributedNode node = new DistributedNode(
                nodeId, partitionId, 2, listenPort, "127.0.0.1", peerPort,
                manifestDir, List.of("historical.parquet", "stream.parquet"),
                msg -> System.out.printf("[%s] applied %s#%d key=%s nB=%d snap=%d%n",
                        nodeId, msg.sourceNodeId, msg.sequenceNumber, msg.compositeKey, msg.nB, msg.snapshotId))) {

            System.out.printf("[%s] listening on 127.0.0.1:%d (partition %d, peer port %d)%n",
                    nodeId, node.listenPort(), partitionId, peerPort);

            if (sendDemo) {
                Thread.sleep(600);
                for (int i = 1; i <= 3; i++) {
                    CorrectionMessage msg = CorrectionMessage.create(
                            node.currentSnapshotId(), node.allocateOutgoingSequence(),
                            nodeId, partitionId, "node-00" + i + "|svc-00",
                            2, new double[]{41.0 + i, 52.0, 88.0 + i}, new double[]{1.1, 0.7, 3.2});
                    boolean ok = node.sendCorrectionToPeer(msg);
                    System.out.printf("[%s] sent seq=%d to peer ok=%s%n", nodeId, msg.sequenceNumber, ok);
                }
                Thread.sleep(400);
                System.out.println(new ObjectMapper().writeValueAsString(node.status()));
                return;
            }

            // Keep alive for interactive two-process runs until interrupted
            Thread.currentThread().join();
        }
    }
}
