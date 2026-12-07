package com.mltool.dto;

import java.util.List;

public class AttributeMeta {

    private String name;
    private boolean numeric;
    private List<String> nominalValues;

    public AttributeMeta() {
    }

    public AttributeMeta(String name, boolean numeric, List<String> nominalValues) {
        this.name = name;
        this.numeric = numeric;
        this.nominalValues = nominalValues;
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
}
