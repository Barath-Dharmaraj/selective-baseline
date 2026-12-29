package com.sbr.model;

import org.junit.jupiter.api.Test;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class IsolationForestScoreParityTest {

    @Test
    void javaTreeAndOnnxMatchPythonReference() throws Exception {
        Path modelsDir = Path.of("models");
        ScoreVerifyMain.Report r = ScoreVerifyMain.verify(
                modelsDir.resolve("trees.json"),
                modelsDir.resolve("anomaly_model.onnx"),
                modelsDir.resolve("python_reference_scores.json")
        );

        assertTrue(r.rows > 0, "Expected reference rows");
        assertTrue(r.maxDiffTreeVsSklearn <= 1e-5,
                "Java tree vs Python sklearn max diff too large: " + r.maxDiffTreeVsSklearn);
        assertTrue(r.maxDiffOnnxJavaVsOnnxPy <= 1e-5,
                "Java ONNX vs Python ONNX max diff too large: " + r.maxDiffOnnxJavaVsOnnxPy);
        assertTrue(r.maxDiffOnnxJavaVsSklearn <= 1e-5,
                "Java ONNX vs Python sklearn max diff too large: " + r.maxDiffOnnxJavaVsSklearn);
        assertEquals(0, r.labelMismatchTreeVsSklearn, "Tree vs sklearn label mismatches");
        assertEquals(0, r.labelMismatchOnnxJavaVsOnnxPy, "Java ONNX vs Python ONNX label mismatches");
        assertEquals(0, r.labelMismatchTreeVsOnnxJava, "Java tree vs Java ONNX label mismatches");
    }
}
