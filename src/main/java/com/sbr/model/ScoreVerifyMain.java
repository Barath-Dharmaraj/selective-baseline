package com.sbr.model;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Locale;

public final class ScoreVerifyMain {

    public static final class Report {
        public final int rows;
        public final double maxDiffTreeVsSklearn;
        public final double meanDiffTreeVsSklearn;
        public final int labelMismatchTreeVsSklearn;
        public final double maxDiffOnnxJavaVsOnnxPy;
        public final double meanDiffOnnxJavaVsOnnxPy;
        public final int labelMismatchOnnxJavaVsOnnxPy;
        public final double maxDiffOnnxJavaVsSklearn;
        public final int labelMismatchOnnxJavaVsSklearn;
        public final double maxDiffTreeVsOnnxJava;
        public final int labelMismatchTreeVsOnnxJava;

        public Report(int rows,
                      double maxDiffTreeVsSklearn,
                      double meanDiffTreeVsSklearn,
                      int labelMismatchTreeVsSklearn,
                      double maxDiffOnnxJavaVsOnnxPy,
                      double meanDiffOnnxJavaVsOnnxPy,
                      int labelMismatchOnnxJavaVsOnnxPy,
                      double maxDiffOnnxJavaVsSklearn,
                      int labelMismatchOnnxJavaVsSklearn,
                      double maxDiffTreeVsOnnxJava,
                      int labelMismatchTreeVsOnnxJava) {
            this.rows = rows;
            this.maxDiffTreeVsSklearn = maxDiffTreeVsSklearn;
            this.meanDiffTreeVsSklearn = meanDiffTreeVsSklearn;
            this.labelMismatchTreeVsSklearn = labelMismatchTreeVsSklearn;
            this.maxDiffOnnxJavaVsOnnxPy = maxDiffOnnxJavaVsOnnxPy;
            this.meanDiffOnnxJavaVsOnnxPy = meanDiffOnnxJavaVsOnnxPy;
            this.labelMismatchOnnxJavaVsOnnxPy = labelMismatchOnnxJavaVsOnnxPy;
            this.maxDiffOnnxJavaVsSklearn = maxDiffOnnxJavaVsSklearn;
            this.labelMismatchOnnxJavaVsSklearn = labelMismatchOnnxJavaVsSklearn;
            this.maxDiffTreeVsOnnxJava = maxDiffTreeVsOnnxJava;
            this.labelMismatchTreeVsOnnxJava = labelMismatchTreeVsOnnxJava;
        }
    }

    public static Report verify(Path treesPath, Path onnxPath, Path refPath) throws IOException, OrtException {
        IsolationForestModel model = IsolationForestModel.load(treesPath);
        ObjectMapper mapper = new ObjectMapper();
        JsonNode ref = mapper.readTree(refPath.toFile());
        JsonNode rowsNode = ref.get("rows");
        String inputName = ref.get("onnx_input_name").asText();

        int n = rowsNode.size();
        int f = model.getFeatureCount();
        float[][] features = new float[n][f];
        float[] flat = new float[n * f];
        double[] skDecision = new double[n];
        int[] skLabel = new int[n];
        double[] pyOnnxScore = new double[n];
        int[] pyOnnxLabel = new int[n];

        for (int i = 0; i < n; i++) {
            JsonNode row = rowsNode.get(i);
            JsonNode featNode = row.get("features");
            for (int j = 0; j < f; j++) {
                float v = (float) featNode.get(j).asDouble();
                features[i][j] = v;
                flat[i * f + j] = v;
            }
            skDecision[i] = row.get("sklearn_decision").asDouble();
            skLabel[i] = row.get("sklearn_label").asInt();
            pyOnnxScore[i] = row.get("onnx_score").asDouble();
            pyOnnxLabel[i] = row.get("onnx_label").asInt();
        }

        double[] javaTreeScore = new double[n];
        int[] javaTreeLabel = new int[n];
        for (int i = 0; i < n; i++) {
            double s = model.decisionFunction(features[i]);
            javaTreeScore[i] = s;
            javaTreeLabel[i] = (s < 0.0) ? -1 : 1;
        }

        double[] javaOnnxScore = new double[n];
        int[] javaOnnxLabel = new int[n];
        try (OrtEnvironment env = OrtEnvironment.getEnvironment();
             OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
             OrtSession session = env.createSession(onnxPath.toString(), opts);
             OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), new long[]{n, f});
             OrtSession.Result result = session.run(Collections.singletonMap(inputName, inputTensor))) {

            long[][] labelOut = (long[][]) result.get(0).getValue();
            float[][] scoreOut = (float[][]) result.get(1).getValue();
            for (int i = 0; i < n; i++) {
                javaOnnxLabel[i] = (int) labelOut[i][0];
                javaOnnxScore[i] = scoreOut[i][0];
            }
        }

        double maxTreeSk = 0.0, sumTreeSk = 0.0;
        int misTreeSk = 0;
        double maxOnnxPy = 0.0, sumOnnxPy = 0.0;
        int misOnnxPy = 0;
        double maxOnnxSk = 0.0;
        int misOnnxSk = 0;
        double maxTreeOnnx = 0.0;
        int misTreeOnnx = 0;

        for (int i = 0; i < n; i++) {
            double dTreeSk = Math.abs(javaTreeScore[i] - skDecision[i]);
            maxTreeSk = Math.max(maxTreeSk, dTreeSk);
            sumTreeSk += dTreeSk;
            if (javaTreeLabel[i] != skLabel[i]) misTreeSk++;

            double dOnnxPy = Math.abs(javaOnnxScore[i] - pyOnnxScore[i]);
            maxOnnxPy = Math.max(maxOnnxPy, dOnnxPy);
            sumOnnxPy += dOnnxPy;
            if (javaOnnxLabel[i] != pyOnnxLabel[i]) misOnnxPy++;

            double dOnnxSk = Math.abs(javaOnnxScore[i] - skDecision[i]);
            maxOnnxSk = Math.max(maxOnnxSk, dOnnxSk);
            if (javaOnnxLabel[i] != skLabel[i]) misOnnxSk++;

            double dTreeOnnx = Math.abs(javaTreeScore[i] - javaOnnxScore[i]);
            maxTreeOnnx = Math.max(maxTreeOnnx, dTreeOnnx);
            if (javaTreeLabel[i] != javaOnnxLabel[i]) misTreeOnnx++;
        }

        return new Report(
                n,
                maxTreeSk, sumTreeSk / n, misTreeSk,
                maxOnnxPy, sumOnnxPy / n, misOnnxPy,
                maxOnnxSk, misOnnxSk,
                maxTreeOnnx, misTreeOnnx
        );
    }

    public static void main(String[] args) throws Exception {
        Path modelsDir = args.length > 0 ? Path.of(args[0]) : Path.of("models");
        Report r = verify(
                modelsDir.resolve("trees.json"),
                modelsDir.resolve("anomaly_model.onnx"),
                modelsDir.resolve("python_reference_scores.json")
        );

        System.out.printf(Locale.ROOT, "Verified %d reference rows%n", r.rows);
        System.out.printf(Locale.ROOT, "Java tree vs Python sklearn   : maxAbsDiff=%.3e meanAbsDiff=%.3e labelMismatches=%d%n",
                r.maxDiffTreeVsSklearn, r.meanDiffTreeVsSklearn, r.labelMismatchTreeVsSklearn);
        System.out.printf(Locale.ROOT, "Java ONNX vs Python ONNX      : maxAbsDiff=%.3e meanAbsDiff=%.3e labelMismatches=%d%n",
                r.maxDiffOnnxJavaVsOnnxPy, r.meanDiffOnnxJavaVsOnnxPy, r.labelMismatchOnnxJavaVsOnnxPy);
        System.out.printf(Locale.ROOT, "Java ONNX vs Python sklearn   : maxAbsDiff=%.3e labelMismatches=%d%n",
                r.maxDiffOnnxJavaVsSklearn, r.labelMismatchOnnxJavaVsSklearn);
        System.out.printf(Locale.ROOT, "Java tree vs Java ONNX        : maxAbsDiff=%.3e labelMismatches=%d%n",
                r.maxDiffTreeVsOnnxJava, r.labelMismatchTreeVsOnnxJava);

        double tol = 1e-5;
        if (r.maxDiffTreeVsSklearn > tol
                || r.maxDiffOnnxJavaVsOnnxPy > tol
                || r.maxDiffOnnxJavaVsSklearn > tol
                || r.labelMismatchTreeVsSklearn > 0
                || r.labelMismatchOnnxJavaVsOnnxPy > 0) {
            System.exit(1);
        }
    }
}
