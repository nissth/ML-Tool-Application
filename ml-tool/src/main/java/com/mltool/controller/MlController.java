package com.mltool.controller;

import com.mltool.dto.TrainResponse;
import com.mltool.service.WekaService;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.MultipartException;
import org.springframework.web.multipart.MultipartFile;

import java.util.Map;

@RestController
@RequestMapping(value = "/api/ml", produces = MediaType.APPLICATION_JSON_VALUE)
public class MlController {

    private final WekaService wekaService;

    public MlController(WekaService wekaService) {
        this.wekaService = wekaService;
    }

    @PostMapping(value = "/upload", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> uploadDataset(@RequestParam("file") MultipartFile file) {
        try {
            TrainResponse response = wekaService.trainAndEvaluate(file);
            return ResponseEntity.ok(response);
        } catch (IllegalArgumentException ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        } catch (Throwable ex) {
            String message = ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName();
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("error", "Dataset analysis failed: " + message));
        }
    }

    @PostMapping(value = "/predict", consumes = MediaType.APPLICATION_JSON_VALUE)
    public ResponseEntity<?> predict(
            @RequestBody Map<String, String> inputValues,
            @RequestParam(value = "algorithm", required = false) String algorithm
    ) {
        try {
            String prediction = wekaService.predict(inputValues, algorithm);
            String usedAlgorithm = (algorithm == null || algorithm.trim().isEmpty())
                    ? wekaService.getBestAlgorithmName()
                    : algorithm.trim();
            return ResponseEntity.ok(Map.of(
                    "prediction", prediction,
                    "algorithm", usedAlgorithm != null ? usedAlgorithm : ""
            ));
        } catch (IllegalArgumentException | IllegalStateException ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        } catch (Throwable ex) {
            String message = ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName();
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("error", "Prediction failed: " + message));
        }
    }

    @GetMapping("/sample")
    public ResponseEntity<?> getSampleInstance() {
        try {
            Map<String, Object> sample = wekaService.getRandomSampleInstance();
            return ResponseEntity.ok(sample);
        } catch (IllegalStateException ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        } catch (Throwable ex) {
            String message = ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName();
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("error", "Failed to load sample instance: " + message));
        }
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<Map<String, String>> handleMaxSizeException(MaxUploadSizeExceededException ex) {
        return ResponseEntity.status(HttpStatus.PAYLOAD_TOO_LARGE)
                .body(Map.of("error", "Uploaded file exceeds the maximum allowed size (50 MB)."));
    }

    @ExceptionHandler(MultipartException.class)
    public ResponseEntity<Map<String, String>> handleMultipartException(MultipartException ex) {
        return ResponseEntity.badRequest()
                .body(Map.of("error", "Invalid file upload request. Please upload a valid .arff file."));
    }
}
