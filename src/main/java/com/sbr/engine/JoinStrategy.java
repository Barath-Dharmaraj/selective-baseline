package com.sbr.engine;

import com.sbr.core.BaselineSnapshot;
import com.sbr.core.KeyDictionary;

import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

public interface JoinStrategy {

    int ERROR_STATUS_THRESHOLD = 400;

    String name();

    void buildFeatures(int[] keyIds,
                       double[] cpu,
                       double[] mem,
                       double[] latency,
                       int[] statusCode,
                       int count,
                       FloatBuffer outFeatures);

    final class HashMapJoin implements JoinStrategy {
        private static final class Entry {
            final double meanCpu, meanMem, meanLat;
            final double stdCpu, stdMem, stdLat;

            Entry(double meanCpu, double meanMem, double meanLat,
                  double stdCpu, double stdMem, double stdLat) {
                this.meanCpu = meanCpu;
                this.meanMem = meanMem;
                this.meanLat = meanLat;
                this.stdCpu = stdCpu;
                this.stdMem = stdMem;
                this.stdLat = stdLat;
            }
        }

        private final Map<String, Entry> map = new HashMap<>();
        private final String[] keyNames;

        public HashMapJoin(BaselineSnapshot snap, KeyDictionary dict) {
            this.keyNames = new String[snap.keyCount()];
            for (int k = 0; k < snap.keyCount(); k++) {
                String name = dict.nameOf(k);
                keyNames[k] = name;
                map.put(name, new Entry(
                        snap.mean(k, 0), snap.mean(k, 1), snap.mean(k, 2),
                        snap.std(k, 0), snap.std(k, 1), snap.std(k, 2)));
            }
        }

        @Override
        public String name() {
            return "hashmap_baseline";
        }

        @Override
        public void buildFeatures(int[] keyIds, double[] cpu, double[] mem, double[] latency,
                                  int[] statusCode, int count, FloatBuffer outFeatures) {
            for (int i = 0; i < count; i++) {
                Entry e = map.get(keyNames[keyIds[i]]);
                double z0 = e.stdCpu > 0.0 ? (cpu[i] - e.meanCpu) / e.stdCpu : 0.0;
                double z1 = e.stdMem > 0.0 ? (mem[i] - e.meanMem) / e.stdMem : 0.0;
                double z2 = e.stdLat > 0.0 ? (latency[i] - e.meanLat) / e.stdLat : 0.0;
                int base = i * 4;
                outFeatures.put(base, (float) z0);
                outFeatures.put(base + 1, (float) z1);
                outFeatures.put(base + 2, (float) z2);
                outFeatures.put(base + 3, statusCode[i] >= ERROR_STATUS_THRESHOLD ? 1.0f : 0.0f);
            }
        }
    }

    final class PrimitiveArrayJoin implements JoinStrategy {
        private final double[] meanCpu, meanMem, meanLat;
        private final double[] stdCpu, stdMem, stdLat;
        private final double[] invStdCpu, invStdMem, invStdLat;

        public PrimitiveArrayJoin(BaselineSnapshot snap) {
            int n = snap.keyCount();
            meanCpu = new double[n];
            meanMem = new double[n];
            meanLat = new double[n];
            stdCpu = new double[n];
            stdMem = new double[n];
            stdLat = new double[n];
            invStdCpu = new double[n];
            invStdMem = new double[n];
            invStdLat = new double[n];
            for (int k = 0; k < n; k++) {
                meanCpu[k] = snap.mean(k, 0);
                meanMem[k] = snap.mean(k, 1);
                meanLat[k] = snap.mean(k, 2);
                stdCpu[k] = snap.std(k, 0);
                stdMem[k] = snap.std(k, 1);
                stdLat[k] = snap.std(k, 2);
                invStdCpu[k] = snap.invStd(k, 0);
                invStdMem[k] = snap.invStd(k, 1);
                invStdLat[k] = snap.invStd(k, 2);
            }
        }

        @Override
        public String name() {
            return "primitive_array";
        }

        @Override
        public void buildFeatures(int[] keyIds, double[] cpu, double[] mem, double[] latency,
                                  int[] statusCode, int count, FloatBuffer outFeatures) {
            for (int i = 0; i < count; i++) {
                int k = keyIds[i];
                double z0 = stdCpu[k] > 0.0 ? (cpu[i] - meanCpu[k]) * invStdCpu[k] : 0.0;
                double z1 = stdMem[k] > 0.0 ? (mem[i] - meanMem[k]) * invStdMem[k] : 0.0;
                double z2 = stdLat[k] > 0.0 ? (latency[i] - meanLat[k]) * invStdLat[k] : 0.0;
                int base = i * 4;
                outFeatures.put(base, (float) z0);
                outFeatures.put(base + 1, (float) z1);
                outFeatures.put(base + 2, (float) z2);
                outFeatures.put(base + 3, statusCode[i] >= ERROR_STATUS_THRESHOLD ? 1.0f : 0.0f);
            }
        }
    }
}
