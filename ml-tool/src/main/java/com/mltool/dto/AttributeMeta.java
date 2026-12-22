package com.mltool.dto;

import java.util.List;

public class AttributeMeta {

    private String name;
    private boolean numeric;
    private List<String> nominalValues;
    private Double minValue;
    private Double maxValue;
    private boolean integerOnly;

    public AttributeMeta() {
    }

    public AttributeMeta(String name, boolean numeric, List<String> nominalValues) {
        this(name, numeric, nominalValues, null, null, false);
    }

    public AttributeMeta(
            String name,
            boolean numeric,
            List<String> nominalValues,
            Double minValue,
            Double maxValue,
            boolean integerOnly
    ) {
        this.name = name;
        this.numeric = numeric;
        this.nominalValues = nominalValues;
        this.minValue = minValue;
        this.maxValue = maxValue;
        this.integerOnly = integerOnly;
    }

    public String getName() {
        return name;
    }

    public void setName(String name) {
        this.name = name;
    }

    public boolean isNumeric() {
        return numeric;
    }

    public void setNumeric(boolean numeric) {
        this.numeric = numeric;
    }

    public List<String> getNominalValues() {
        return nominalValues;
    }

    public void setNominalValues(List<String> nominalValues) {
        this.nominalValues = nominalValues;
    }

    public Double getMinValue() {
        return minValue;
    }

    public void setMinValue(Double minValue) {
        this.minValue = minValue;
    }

    public Double getMaxValue() {
        return maxValue;
    }

    public void setMaxValue(Double maxValue) {
        this.maxValue = maxValue;
    }

    public boolean isIntegerOnly() {
        return integerOnly;
    }

    public void setIntegerOnly(boolean integerOnly) {
        this.integerOnly = integerOnly;
    }
}
