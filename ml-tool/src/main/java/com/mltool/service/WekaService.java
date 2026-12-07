package com.mltool.service;

import com.mltool.dto.AttributeMeta;
import com.mltool.dto.TrainResponse;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.MultilayerPerceptron;
import weka.classifiers.functions.SMO;
import weka.classifiers.lazy.IBk;
import weka.classifiers.meta.AdaBoostM1;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.CSVLoader;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.unsupervised.attribute.Discretize;
import weka.filters.unsupervised.attribute.NominalToBinary;
import weka.filters.unsupervised.attribute.Normalize;
import weka.filters.unsupervised.attribute.NumericToNominal;
import weka.filters.unsupervised.attribute.StringToNominal;

import java.io.File;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;

@Service
public class WekaService {

    private Classifier bestClassifier;
    private Filter bestFilter;
    private Instances rawHeader;

    private static class AlgorithmSpec {
        final String name;
        final Supplier<Classifier> classifierFactory;
        final Supplier<Filter> filterFactory;

        AlgorithmSpec(String name, Supplier<Classifier> classifierFactory, Supplier<Filter> filterFactory) {
            this.name = name;
            this.classifierFactory = classifierFactory;
            this.filterFactory = filterFactory;
        }
    }

    public synchronized TrainResponse trainAndEvaluate(MultipartFile file) throws Exception {
        Instances rawData = loadDataset(file);
        int totalInstances = rawData.numInstances();

        List<AlgorithmSpec> algorithms = buildAlgorithmSpecs();
        Map<String, Double> allResults = new LinkedHashMap<>();

        String winningName = null;
        double winningRawAccuracy = -1.0;
        double winningRoundedAccuracy = 0.0;
        int winningCorrect = 0;
        Supplier<Classifier> winningClassifierFactory = null;
        Filter winningFilter = null;
        Instances winningProcessedData = null;

        for (AlgorithmSpec spec : algorithms) {
            Instances dataCopy = new Instances(rawData);
            Filter filter = spec.filterFactory.get();
            Instances processedData;

            if (filter != null) {
                filter.setInputFormat(dataCopy);
                processedData = Filter.useFilter(dataCopy, filter);
            } else {
                processedData = dataCopy;
            }

            if (processedData.classIndex() < 0) {
                processedData.setClassIndex(processedData.numAttributes() - 1);
            }

            Classifier evalClassifier = spec.classifierFactory.get();
            int folds = Math.min(10, processedData.numInstances());

            Evaluation eval = new Evaluation(processedData);
            eval.crossValidateModel(evalClassifier, processedData, folds, new Random(1));

            double rawPct = eval.pctCorrect();
            double roundedPct = roundTwoDecimals(rawPct);
            int correct = (int) eval.correct();

            allResults.put(spec.name, roundedPct);

            if (rawPct > winningRawAccuracy) {
                winningRawAccuracy = rawPct;
                winningRoundedAccuracy = roundedPct;
                winningCorrect = correct;
                winningName = spec.name;
                winningClassifierFactory = spec.classifierFactory;
                winningFilter = filter;
                winningProcessedData = processedData;
            }
        }

        if (winningClassifierFactory == null || winningProcessedData == null) {
            throw new IllegalStateException("No classification algorithm could be evaluated on this dataset.");
        }

        Classifier trainedBestClassifier = winningClassifierFactory.get();
        trainedBestClassifier.buildClassifier(winningProcessedData);

        this.bestClassifier = trainedBestClassifier;
        this.bestFilter = winningFilter;
        this.rawHeader = new Instances(rawData, 0);

        List<AttributeMeta> attributes = extractAttributes(rawData);

        return new TrainResponse(
                winningName,
                winningRoundedAccuracy,
                winningCorrect,
                totalInstances,
                allResults,
                attributes
        );
    }

    public synchronized String predict(Map<String, String> inputValues) throws Exception {
        if (this.bestClassifier == null || this.rawHeader == null) {
            throw new IllegalStateException("No trained model is loaded. Please upload and evaluate a dataset first.");
        }
        if (inputValues == null) {
            throw new IllegalArgumentException("Input attribute values must not be null.");
        }

        Instances singleDataset = new Instances(this.rawHeader, 1);
        singleDataset.setClassIndex(this.rawHeader.classIndex());

        DenseInstance instance = new DenseInstance(this.rawHeader.numAttributes());
        instance.setDataset(singleDataset);

        for (int i = 0; i < this.rawHeader.numAttributes(); i++) {
            if (i == this.rawHeader.classIndex()) {
                instance.setMissing(i);
                continue;
            }

            Attribute attr = this.rawHeader.attribute(i);
            String rawValue = inputValues.get(attr.name());
            if (rawValue == null || rawValue.trim().isEmpty()) {
                throw new IllegalArgumentException("Missing value for attribute: " + attr.name());
            }

            String trimmed = rawValue.trim();
            if (attr.isNumeric()) {
                try {
                    double numericValue = Double.parseDouble(trimmed.replace(',', '.'));
                    instance.setValue(i, numericValue);
                } catch (NumberFormatException ex) {
                    throw new IllegalArgumentException(
                            "Invalid numeric value '" + trimmed + "' for attribute: " + attr.name()
                    );
                }
            } else if (attr.isNominal()) {
                int valueIndex = attr.indexOfValue(trimmed);
                if (valueIndex < 0) {
                    throw new IllegalArgumentException(
                            "Invalid nominal value '" + trimmed + "' for attribute: " + attr.name()
                    );
                }
                instance.setValue(i, valueIndex);
            } else {
                instance.setValue(i, trimmed);
            }
        }

        singleDataset.add(instance);

        Instances dataToClassify = singleDataset;
        if (this.bestFilter != null) {
            dataToClassify = Filter.useFilter(singleDataset, this.bestFilter);
        }

        if (dataToClassify.classIndex() < 0) {
            dataToClassify.setClassIndex(dataToClassify.numAttributes() - 1);
        }

        double predictedIndex = this.bestClassifier.classifyInstance(dataToClassify.instance(0));
        if (Utils.isMissingValue(predictedIndex)) {
            throw new IllegalStateException("The classifier could not predict a class label for the given input.");
        }

        return dataToClassify.classAttribute().value((int) predictedIndex);
    }

    private Instances loadDataset(MultipartFile file) throws Exception {
        if (file == null || file.isEmpty()) {
            throw new IllegalArgumentException("Uploaded file is empty. Please select a valid .arff or .csv file.");
        }

        String originalFilename = file.getOriginalFilename();
        if (originalFilename == null) {
            throw new IllegalArgumentException("Uploaded file must have a valid filename (.arff or .csv).");
        }

        String lowerName = originalFilename.toLowerCase(Locale.ROOT);
        boolean isCsv = lowerName.endsWith(".csv");
        boolean isArff = lowerName.endsWith(".arff");
        if (!isCsv && !isArff) {
            throw new IllegalArgumentException("Unsupported file format. Only .arff and .csv files are supported.");
        }

        File tempFile = Files.createTempFile("ml-tool-", isCsv ? ".csv" : ".arff").toFile();
        try {
            file.transferTo(tempFile);

            Instances data;
            if (isCsv) {
                CSVLoader loader = new CSVLoader();
                loader.setSource(tempFile);
                data = loader.getDataSet();
            } else {
                DataSource source = new DataSource(tempFile.getAbsolutePath());
                data = source.getDataSet();
            }

            if (data == null || data.numAttributes() < 2) {
                throw new IllegalArgumentException("Dataset must contain at least one feature attribute and one target class column.");
            }
            if (data.numInstances() < 2) {
                throw new IllegalArgumentException("Dataset must contain at least 2 instances for cross-validation.");
            }

            data.setClassIndex(data.numAttributes() - 1);

            if (data.classAttribute().isNumeric()) {
                NumericToNominal numericToNominal = new NumericToNominal();
                numericToNominal.setOptions(new String[]{"-R", "last"});
                numericToNominal.setInputFormat(data);
                data = Filter.useFilter(data, numericToNominal);
                data.setClassIndex(data.numAttributes() - 1);
            } else if (data.classAttribute().isString()) {
                StringToNominal stringToNominal = new StringToNominal();
                stringToNominal.setOptions(new String[]{"-R", "last"});
                stringToNominal.setInputFormat(data);
                data = Filter.useFilter(data, stringToNominal);
                data.setClassIndex(data.numAttributes() - 1);
            }

            if (!data.classAttribute().isNominal()) {
                throw new IllegalArgumentException("Target (last) column could not be converted to a nominal class attribute.");
            }

            return data;
        } finally {
            if (tempFile.exists()) {
                tempFile.delete();
            }
        }
    }

    private List<AlgorithmSpec> buildAlgorithmSpecs() {
        List<AlgorithmSpec> specs = new ArrayList<>();
        specs.add(new AlgorithmSpec("Naive Bayes", NaiveBayes::new, Discretize::new));
        specs.add(new AlgorithmSpec("3-KNN", () -> new IBk(3), this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("5-KNN", () -> new IBk(5), this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("J48", J48::new, () -> null));
        specs.add(new AlgorithmSpec("Random Forest", RandomForest::new, () -> null));
        specs.add(new AlgorithmSpec("Logistic Regression", Logistic::new, this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("Perceptron", MultilayerPerceptron::new, this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("SVM", SMO::new, this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("AdaBoost", AdaBoostM1::new, () -> null));
        specs.add(new AlgorithmSpec("ZeroR", ZeroR::new, () -> null));
        return specs;
    }

    private Filter createNumericMultiFilter() {
        NominalToBinary nominalToBinary = new NominalToBinary();
        Normalize normalize = new Normalize();
        MultiFilter multiFilter = new MultiFilter();
        multiFilter.setFilters(new Filter[]{nominalToBinary, normalize});
        return multiFilter;
    }

    private List<AttributeMeta> extractAttributes(Instances data) {
        List<AttributeMeta> attributes = new ArrayList<>();
        for (int i = 0; i < data.numAttributes(); i++) {
            if (i == data.classIndex()) {
                continue;
            }
            Attribute attr = data.attribute(i);
            if (attr.isNumeric()) {
                attributes.add(new AttributeMeta(attr.name(), true, Collections.emptyList()));
            } else {
                List<String> nominalValues = new ArrayList<>();
                Enumeration<Object> values = attr.enumerateValues();
                while (values != null && values.hasMoreElements()) {
                    nominalValues.add(String.valueOf(values.nextElement()));
                }
                attributes.add(new AttributeMeta(attr.name(), false, nominalValues));
            }
        }
        return attributes;
    }

    private double roundTwoDecimals(double value) {
        return Math.round(value * 100.0) / 100.0;
    }
}
