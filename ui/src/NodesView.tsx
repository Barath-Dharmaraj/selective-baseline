import type { AppState } from './types';

interface Props {
  state: AppState;
}

export function NodesView({ state }: Props) {
  return (
    <>
      <div className="section-header">
        <div>
          <h1 className="section-title">Distributed Partition Nodes</h1>
          <p className="section-subtitle">
            Local TCP socket peers exchange snapshot IDs and per-key correction deltas only — never raw telemetry events.
          </p>
        </div>
      </div>

      {state.nodes.length === 0 ? (
        <div className="state-banner">No partition nodes reporting status.</div>
      ) : (
        <div className="two-col-grid">
          {state.nodes.map((n) => (
            <section key={n.nodeId} className="panel" aria-label={`Node ${n.nodeId}`}>
              <div className="panel-header">
                <span className="panel-title">
                  {n.nodeId} · partition {n.partitionId}/{n.totalPartitions}
                </span>
                <span className={n.peerReachable ? 'badge proven' : 'badge'}>
                  {n.peerReachable ? 'peer linked' : 'idle'}
                </span>
              </div>
              <div className="node-kv">
                <span className="node-k">Snapshot ID</span>
                <span className="node-v">#{n.snapshotId}</span>
                <span className="node-k">TCP listen port</span>
                <span className="node-v">127.0.0.1:{n.listenPort}</span>
                <span className="node-k">Corrections applied</span>
                <span className="node-v">{n.correctionsApplied}</span>
                <span className="node-k">Corrections sent</span>
                <span className="node-v">{n.correctionsSent}</span>
                <span className="node-k">Duplicates ignored (idempotent)</span>
                <span className="node-v">{n.duplicatesIgnored}</span>
                <span className="node-k">Out-of-order buffered</span>
                <span className="node-v">{n.outOfOrderBuffered}</span>
                <span className="node-k">Checksum failures</span>
                <span className="node-v" style={{ color: n.checksumFailures > 0 ? 'var(--red)' : undefined }}>
                  {n.checksumFailures}
                </span>
                <span className="node-k">Certificates rejected</span>
                <span className="node-v" style={{ color: (n.certificatesRejected ?? 0) > 0 ? 'var(--red)' : undefined }}>
                  {n.certificatesRejected ?? 0}
                </span>
                <span className="node-k">Wire bytes received</span>
                <span className="node-v">{n.bytesReceived.toLocaleString()} B</span>
                <span className="node-k">Wire bytes sent</span>
                <span className="node-v">{n.bytesSent.toLocaleString()} B</span>
              </div>
              <div style={{ padding: '6px 14px', borderTop: '1px solid var(--border)', fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.03em' }}>
                Recent correction deltas
              </div>
              {n.recentCorrections.length === 0 ? (
                <div style={{ padding: '10px 14px', fontSize: 12, color: 'var(--text-muted)' }}>
                  No corrections applied yet.
                </div>
              ) : (
                <ul className="mono-list">
                  {n.recentCorrections.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              )}
            </section>
          ))}
        </div>
      )}

      <div className="state-banner">
        Peers exchange aggregate deltas and SHA-256 certificates only (never raw events). Because a peer has no raw batches, it checks only internal consistency (hashes, both model hashes, reverse-Chan math, guard, inequality, decision, and stored peer anchor) — not whether recorded <code>m</code>, <code>Z</code>, or <code>scoresHash</code> are truthful. Two colluding or compromised nodes can still forge history. Manifests use an Iceberg-style local format over Parquet (<code>data/manifests/</code>).
      </div>
    </>
  );
}
