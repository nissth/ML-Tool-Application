package com.mltool.service;

import com.mltool.dto.AttributeMeta;
import com.mltool.dto.TrainResponse;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.LinearRegression;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.MultilayerPerceptron;
import weka.classifiers.functions.SMO;
import weka.classifiers.lazy.IBk;
import weka.classifiers.meta.AdaBoostM1;
import weka.classifiers.meta.ClassificationViaRegression;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.EuclideanDistance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SelectedTag;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.neighboursearch.BallTree;
import weka.core.neighboursearch.LinearNNSearch;
import weka.core.neighboursearch.NearestNeighbourSearch;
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
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Function;
import java.util.function.Supplier;

@Service
public class WekaService {

    private String bestAlgorithmName;
    private final Map<String, TrainedModelSlot> modelSlots = new LinkedHashMap<>();
    private Instances rawHeader;
    private Instances storedRawData;
    private int lastSampleIndex = -1;
    private final Random sampleRandom = new Random();

    private static class TrainedModelSlot {
        final String name;
        final Function<Instances, Classifier> classifierFactory;
        final Filter filter;
        final Instances processedData;
        Classifier classifier;

        TrainedModelSlot(
                String name,
                Function<Instances, Classifier> classifierFactory,
                Filter filter,
                Instances processedData,
                Classifier classifier
        ) {
            this.name = name;
            this.classifierFactory = classifierFactory;
            this.filter = filter;
            this.processedData = processedData;
            this.classifier = classifier;
        }
    }

    private static class AlgorithmSpec {
        final String name;
        final Function<Instances, Classifier> classifierFactory;
        final Supplier<Filter> filterFactory;

        AlgorithmSpec(String name, Function<Instances, Classifier> classifierFactory, Supplier<Filter> filterFactory) {
            this.name = name;
            this.classifierFactory = classifierFactory;
            this.filterFactory = filterFactory;
        }
    }

    private static class EvalResult {
        final String name;
        final double rawPct;
        final double roundedPct;
        final int correct;
        final Function<Instances, Classifier> classifierFactory;
        final Filter filter;
        final Instances processedData;

        EvalResult(
                String name,
                double rawPct,
                double roundedPct,
                int correct,
                Function<Instances, Classifier> classifierFactory,
                Filter filter,
                Instances processedData
        ) {
            this.name = name;
            this.rawPct = rawPct;
            this.roundedPct = roundedPct;
            this.correct = correct;
            this.classifierFactory = classifierFactory;
            this.filter = filter;
            this.processedData = processedData;
        }
    }

    public synchronized TrainResponse trainAndEvaluate(MultipartFile file) throws Exception {
        Instances rawData = loadDataset(file);
        int totalInstances = rawData.numInstances();

        List<AlgorithmSpec> algorithms = buildAlgorithmSpecs();
        int availableCores = Runtime.getRuntime().availableProcessors();
        int targetThreads = Math.max(2, availableCores - 2);
        int threads = Math.max(1, Math.min(algorithms.size(), targetThreads));
        ExecutorService executor = Executors.newFixedThreadPool(threads);

        List<EvalResult> evalResults = new ArrayList<>();
        try {
            List<Callable<EvalResult>> tasks = new ArrayList<>();
            for (AlgorithmSpec spec : algorithms) {
                tasks.add(() -> evaluateAlgorithm(spec, rawData));
            }

            List<Future<EvalResult>> futures = executor.invokeAll(tasks);
            for (Future<EvalResult> future : futures) {
                try {
                    evalResults.add(future.get());
                } catch (ExecutionException ex) {
                    Throwable cause = ex.getCause();
                    if (cause instanceof Exception) {
                        throw (Exception) cause;
                    }
                    throw new RuntimeException(cause);
                }
            }
        } finally {
            executor.shutdownNow();
        }

        Map<String, Double> allResults = new LinkedHashMap<>();
        EvalResult winner = null;

        for (EvalResult result : evalResults) {
            allResults.put(result.name, result.roundedPct);
            if (winner == null || result.rawPct > winner.rawPct) {
                winner = result;
            }
        }

        if (winner == null) {
            throw new IllegalStateException("No classification algorithm could be evaluated on this dataset.");
        }

        Classifier trainedBestClassifier = winner.classifierFactory.apply(winner.processedData);
        trainedBestClassifier.buildClassifier(winner.processedData);

        this.modelSlots.clear();
        for (EvalResult result : evalResults) {
            Classifier initialClassifier = result.name.equals(winner.name) ? trainedBestClassifier : null;
            this.modelSlots.put(
                    result.name,
                    new TrainedModelSlot(
                            result.name,
                            result.classifierFactory,
                            result.filter,
                            result.processedData,
                            initialClassifier
                    )
            );
        }

        this.bestAlgorithmName = winner.name;
        this.rawHeader = new Instances(rawData, 0);
        this.storedRawData = new Instances(rawData);
        this.lastSampleIndex = -1;

        List<AttributeMeta> attributes = extractAttributes(rawData);

        return new TrainResponse(
                winner.name,
                winner.roundedPct,
                winner.correct,
                totalInstances,
                allResults,
                attributes
        );
    }

    private EvalResult evaluateAlgorithm(AlgorithmSpec spec, Instances rawData) throws Exception {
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

        Classifier evalClassifier = spec.classifierFactory.apply(processedData);
        int folds = Math.min(10, processedData.numInstances());

        Evaluation eval = new Evaluation(processedData);
        eval.crossValidateModel(evalClassifier, processedData, folds, new Random(1));

        double rawPct = eval.pctCorrect();
        double roundedPct = roundTwoDecimals(rawPct);
        int correct = (int) eval.correct();

        return new EvalResult(
                spec.name,
                rawPct,
                roundedPct,
                correct,
                spec.classifierFactory,
                filter,
                processedData
        );
    }

    public synchronized String predict(Map<String, String> inputValues) throws Exception {
        return predict(inputValues, null);
    }

    public synchronized String predict(Map<String, String> inputValues, String algorithmName) throws Exception {
        if (this.modelSlots.isEmpty() || this.rawHeader == null) {
            throw new IllegalStateException("No trained model is loaded. Please upload and evaluate an .arff dataset first.");
        }
        if (inputValues == null) {
            throw new IllegalArgumentException("Input attribute values must not be null.");
        }

        String targetAlgorithm = (algorithmName == null || algorithmName.trim().isEmpty())
                ? this.bestAlgorithmName
                : algorithmName.trim();

        TrainedModelSlot slot = this.modelSlots.get(targetAlgorithm);
        if (slot == null) {
            throw new IllegalArgumentException("Unknown algorithm selected: " + targetAlgorithm);
        }

        if (slot.classifier == null) {
            Classifier trained = slot.classifierFactory.apply(slot.processedData);
            trained.buildClassifier(slot.processedData);
            slot.classifier = trained;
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
        if (slot.filter != null) {
            dataToClassify = Filter.useFilter(singleDataset, slot.filter);
        }

        if (dataToClassify.classIndex() < 0) {
            dataToClassify.setClassIndex(dataToClassify.numAttributes() - 1);
        }

        double predictedIndex = slot.classifier.classifyInstance(dataToClassify.instance(0));
        if (Utils.isMissingValue(predictedIndex)) {
            throw new IllegalStateException("The classifier could not predict a class label for the given input.");
        }

        return dataToClassify.classAttribute().value((int) predictedIndex);
    }

    public synchronized String getBestAlgorithmName() {
        return this.bestAlgorithmName;
    }

    public synchronized Map<String, Object> getRandomSampleInstance() {
        if (this.storedRawData == null || this.storedRawData.numInstances() == 0) {
            throw new IllegalStateException("No dataset is loaded. Please upload an .arff dataset first.");
        }

        int count = this.storedRawData.numInstances();
        int idx = this.sampleRandom.nextInt(count);
        if (count > 1 && idx == this.lastSampleIndex) {
            idx = (idx + 1 + this.sampleRandom.nextInt(count - 1)) % count;
        }
        this.lastSampleIndex = idx;

        Instance row = this.storedRawData.instance(idx);
        Map<String, String> values = new LinkedHashMap<>();

        for (int i = 0; i < this.storedRawData.numAttributes(); i++) {
            if (i == this.storedRawData.classIndex()) {
                continue;
            }
            Attribute attr = this.storedRawData.attribute(i);
            String formattedValue = resolveAttributeValue(row, i, attr);
            values.put(attr.name(), formattedValue);
        }

        String actualClass = row.classIsMissing() ? "" : row.stringValue(this.storedRawData.classIndex());

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("rowIndex", idx + 1);
        response.put("actualClass", actualClass);
        response.put("values", values);
        return response;
    }

    private String resolveAttributeValue(Instance row, int attrIndex, Attribute attr) {
        if (!row.isMissing(attrIndex)) {
            if (attr.isNumeric()) {
                return formatNumericValue(row.value(attrIndex));
            }
            return row.stringValue(attrIndex);
        }

        // Fallback if the sampled instance has '?' for this attribute
        List<Integer> nonMissingRows = new ArrayList<>();
        for (int r = 0; r < this.storedRawData.numInstances(); r++) {
            if (!this.storedRawData.instance(r).isMissing(attrIndex)) {
                nonMissingRows.add(r);
            }
        }
        if (!nonMissingRows.isEmpty()) {
            Instance fallbackRow = this.storedRawData.instance(
                    nonMissingRows.get(this.sampleRandom.nextInt(nonMissingRows.size()))
            );
            if (attr.isNumeric()) {
                return formatNumericValue(fallbackRow.value(attrIndex));
            }
            return fallbackRow.stringValue(attrIndex);
        }

        if (attr.isNumeric()) {
            return "0";
        }
        return attr.numValues() > 0 ? attr.value(0) : "";
    }

    private String formatNumericValue(double val) {
        if (Math.rint(val) == val && Math.abs(val) < 1e15) {
            return String.valueOf((long) val);
        }
        return String.format(Locale.US, "%.4f", val).replaceAll("0+$", "").replaceAll("\\.$", "");
    }

    private Instances loadDataset(MultipartFile file) throws Exception {
        if (file == null || file.isEmpty()) {
            throw new IllegalArgumentException("Uploaded file is empty. Please select a valid .arff file.");
        }

        String originalFilename = file.getOriginalFilename();
        if (originalFilename == null || !originalFilename.toLowerCase(Locale.ROOT).endsWith(".arff")) {
            throw new IllegalArgumentException("Unsupported file format. Only .arff files are accepted.");
        }

        File tempFile = Files.createTempFile("ml-tool-", ".arff").toFile();
        try {
            file.transferTo(tempFile);

            DataSource source = new DataSource(tempFile.getAbsolutePath());
            Instances data = source.getDataSet();

            if (data == null || data.numAttributes() < 2) {
                throw new IllegalArgumentException("Dataset must contain at least one feature attribute and one target class column.");
            }

            data.setClassIndex(data.numAttributes() - 1);
            data.deleteWithMissingClass();

            if (data.numInstances() < 2) {
                throw new IllegalArgumentException("Dataset must contain at least 2 instances with valid class labels for cross-validation.");
            }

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
        specs.add(new AlgorithmSpec("Naive Bayes", data -> new NaiveBayes(), Discretize::new));
        specs.add(new AlgorithmSpec("3-KNN", data -> createKnn(3, data), this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("5-KNN", data -> createKnn(5, data), this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("J48", data -> new J48(), () -> null));
        specs.add(new AlgorithmSpec("Random Forest", this::createRandomForest, () -> null));
        specs.add(new AlgorithmSpec("Logistic Regression", this::createLogistic, this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("Perceptron", this::createPerceptron, this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("SVM", data -> new SMO(), this::createNumericMultiFilter));
        specs.add(new AlgorithmSpec("AdaBoost", data -> new AdaBoostM1(), () -> null));
        specs.add(new AlgorithmSpec("Linear Regression", this::createLinearRegression, this::createNumericMultiFilter));
        return specs;
    }

    private Classifier createKnn(int k, Instances data) {
        IBk knn = new IBk(k);
        try {
            EuclideanDistance distance = new EuclideanDistance();
            distance.setDontNormalize(true);
            NearestNeighbourSearch search = data.numInstances() > 1500
                    ? new BallTree()
                    : new LinearNNSearch();
            search.setDistanceFunction(distance);
            knn.setNearestNeighbourSearchAlgorithm(search);
        } catch (Exception ignored) {
            // Fall back to default IBk search configuration if distance setup fails
        }
        return knn;
    }

    private Classifier createLinearRegression(Instances data) {
        LinearRegression lr = new LinearRegression();
        lr.setAttributeSelectionMethod(
                new SelectedTag(LinearRegression.SELECTION_NONE, LinearRegression.TAGS_SELECTION)
        );
        lr.setEliminateColinearAttributes(false);
        lr.setRidge(1.0e-4);

        ClassificationViaRegression cvr = new ClassificationViaRegression();
        cvr.setClassifier(lr);
        return cvr;
    }

    private Classifier createRandomForest(Instances data) {
        RandomForest rf = new RandomForest();
        rf.setNumExecutionSlots(1);
        return rf;
    }

    private Classifier createLogistic(Instances data) {
        Logistic logistic = new Logistic();
        int params = data.numAttributes() * Math.max(1, data.numClasses() - 1);
        if (params > 100 || data.numInstances() > 1500) {
            logistic.setUseConjugateGradientDescent(true);
            logistic.setMaxIts(100);
        }
        return logistic;
    }

    private Classifier createPerceptron(Instances data) {
        MultilayerPerceptron mlp = new MultilayerPerceptron();
        int features = data.numAttributes() - 1;
        int instances = data.numInstances();
        long complexity = (long) features * instances;

        if (complexity > 500_000) {
            mlp.setHiddenLayers("4");
            mlp.setTrainingTime(15);
            mlp.setValidationSetSize(15);
            mlp.setValidationThreshold(5);
        } else if (complexity > 100_000) {
            mlp.setHiddenLayers("8");
            mlp.setTrainingTime(30);
            mlp.setValidationSetSize(10);
            mlp.setValidationThreshold(10);
        } else if (features > 35 || instances > 1000) {
            mlp.setHiddenLayers("12");
            mlp.setTrainingTime(80);
            mlp.setValidationSetSize(10);
            mlp.setValidationThreshold(10);
        }
        return mlp;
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
                double min = Double.POSITIVE_INFINITY;
                double max = Double.NEGATIVE_INFINITY;
                boolean allIntegers = true;
                boolean hasValid = false;

                for (int r = 0; r < data.numInstances(); r++) {
                    Instance inst = data.instance(r);
                    if (!inst.isMissing(i)) {
                        double val = inst.value(i);
                        hasValid = true;
                        if (val < min) min = val;
                        if (val > max) max = val;
                        if (Math.rint(val) != val) {
                            allIntegers = false;
                        }
                    }
                }

                if (!hasValid) {
                    min = 0.0;
                    max = 100.0;
                    allIntegers = false;
                }

                attributes.add(new AttributeMeta(attr.name(), true, Collections.emptyList(), min, max, allIntegers));
            } else {
                List<String> nominalValues = new ArrayList<>();
                Enumeration<Object> values = attr.enumerateValues();
                while (values != null && values.hasMoreElements()) {
                    nominalValues.add(String.valueOf(values.nextElement()));
                }
                attributes.add(new AttributeMeta(attr.name(), false, nominalValues, null, null, false));
            }
        }
        return attributes;
    }

    private double roundTwoDecimals(double value) {
        return Math.round(value * 100.0) / 100.0;
    }
}
