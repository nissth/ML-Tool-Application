package com.mltool.dto;

import java.util.List;
import java.util.Map;

public class TrainResponse {

    private String bestAlgorithm;
    private double bestAccuracy;
    private int correctInstances;
    private int totalInstances;
    private Map<String, Double> allResults;
    private List<AttributeMeta> attributes;

    public TrainResponse() {
    }

    public TrainResponse(
            String bestAlgorithm,
            double bestAccuracy,
            int correctInstances,
            int totalInstances,
            Map<String, Double> allResults,
            List<AttributeMeta> attributes
    ) {
        this.bestAlgorithm = bestAlgorithm;
        this.bestAccuracy = bestAccuracy;
        this.correctInstances = correctInstances;
        this.totalInstances = totalInstances;
        this.allResults = allResults;
        this.attributes = attributes;
    }

    public String getBestAlgorithm() {
        return bestAlgorithm;
    }

    public void setBestAlgorithm(String bestAlgorithm) {
        this.bestAlgorithm = bestAlgorithm;
    }

    public double getBestAccuracy() {
        return bestAccuracy;
    }

    public void setBestAccuracy(double bestAccuracy) {
        this.bestAccuracy = bestAccuracy;
    }

    public int getCorrectInstances() {
        return correctInstances;
    }

    public void setCorrectInstances(int correctInstances) {
        this.correctInstances = correctInstances;
    }

    public int getTotalInstances() {
        return totalInstances;
    }

    public void setTotalInstances(int totalInstances) {
        this.totalInstances = totalInstances;
    }

    public Map<String, Double> getAllResults() {
        return allResults;
    }

    public void setAllResults(Map<String, Double> allResults) {
        this.allResults = allResults;
    }

    public List<AttributeMeta> getAttributes() {
        return attributes;
    }

    public void setAttributes(List<AttributeMeta> attributes) {
        this.attributes = attributes;
    }
}
