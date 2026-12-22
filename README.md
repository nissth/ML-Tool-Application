# ML Classification Tool

A single-page machine learning classification web application built with **Java 17**, **Spring Boot 3**, and **WEKA 3.8.6**. Upload any `.arff` dataset to automatically benchmark **10 classification algorithms** using cross-validation, compare accuracy scores side by side, and classify new instances in real time using either the best-performing model or any other evaluated algorithm.

---

## Features

- **ARFF Dataset Upload (Drag & Drop / Browse):** Supports `.arff` files up to **50 MB**, automatically treats the last attribute as the target class, drops instances with missing class labels (`?`), and converts numeric/string target columns to nominal (`NumericToNominal` / `StringToNominal`).
- **10-Algorithm Parallel Benchmark:** Evaluates all 10 WEKA classifiers concurrently with `min(10, N)`-fold cross-validation (`Random(1)`) and applies algorithm-specific WEKA preprocessing filter pipelines.
- **Interactive Comparison Table:** Highlights the highest-accuracy algorithm along with its accuracy percentage, correctly classified instance count, preprocessing strategy, and visual progress bars for all 10 models.
- **Active Model Switcher:** Defaults to the highest-accuracy model for predictions, while allowing you to switch to any of the 10 evaluated algorithms via a dropdown without re-uploading the dataset. Non-default models are trained on the full dataset lazily on first use and cached alongside their own fitted preprocessing filters.
- **Dynamic Prediction Form:** Automatically builds `<select>` dropdowns for nominal attributes and `<input type="number" step="any">` inputs (with dataset `[min – max]` range hints) for numeric attributes.
- **Quick Fill Controls:**
  - **Fill from Dataset:** Loads a random real row from the uploaded dataset (automatically filling any `?` attribute values with valid fallbacks) and shows the row's actual class label for easy verification.
  - **Random Values:** Generates realistic random values for every attribute respecting nominal options, numeric `[min, max]` ranges, and integer vs. decimal types.
  - **Clear:** Resets all fields and clears previous predictions.
- **Zero External Frontend Dependencies:** Built with pure HTML5, CSS3, and Vanilla JavaScript served directly from Spring Boot (`src/main/resources/static/index.html`).

---

## Tech Stack

- **Backend:** Java 17+, Spring Boot `3.3.5` (`spring-boot-starter-web`), Maven
- **Machine Learning:** WEKA `3.8.6` (`nz.ac.waikato.cms.weka:weka-stable`)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (SPA, no external CDN or frameworks)

---

## Supported Algorithms & Preprocessing Pipelines

| # | Algorithm | WEKA Implementation | Preprocessing Filter Chain |
|---|---|---|---|
| 1 | **Naive Bayes** | `NaiveBayes` | `Discretize` |
| 2 | **3-KNN** | `IBk(3)` (`LinearNNSearch` / `BallTree` for >1,500 rows) | `MultiFilter` (`NominalToBinary` + `Normalize`) |
| 3 | **5-KNN** | `IBk(5)` (`LinearNNSearch` / `BallTree` for >1,500 rows) | `MultiFilter` (`NominalToBinary` + `Normalize`) |
| 4 | **J48** | `J48` | None (Raw data) |
| 5 | **Random Forest** | `RandomForest` | None (Raw data) |
| 6 | **Logistic Regression** | `Logistic` (Conjugate Gradient on large/wide datasets) | `MultiFilter` (`NominalToBinary` + `Normalize`) |
| 7 | **Perceptron** | `MultilayerPerceptron` (adaptive sizing & early stopping) | `MultiFilter` (`NominalToBinary` + `Normalize`) |
| 8 | **SVM** | `SMO` | `MultiFilter` (`NominalToBinary` + `Normalize`) |
| 9 | **AdaBoost** | `AdaBoostM1` | None (Raw data) |
| 10 | **Linear Regression** | `ClassificationViaRegression` + `LinearRegression` (Ridge `1e-4`) | `MultiFilter` (`NominalToBinary` + `Normalize`) |

> **Filter Reuse at Prediction Time:** Each model retains its training-fitted WEKA `Filter` instance. Incoming prediction instances are transformed directly via `Filter.useFilter(singleDataset, filter)` without re-calling `setInputFormat`, ensuring consistent discretization bins, one-hot encoding, and min-max scaling.

---

## Project Structure

```text
ML-Tool-Application/
├── README.md
└── ml-tool/
    ├── pom.xml
    └── src/
        └── main/
            ├── java/
            │   └── com/
            │       └── mltool/
            │           ├── MlToolApplication.java
            │           ├── controller/
            │           │   └── MlController.java
            │           ├── service/
            │           │   └── WekaService.java
            │           └── dto/
            │               ├── AttributeMeta.java
            │               └── TrainResponse.java
            └── resources/
                ├── application.properties
                └── static/
                    └── index.html
```

---

## REST API Reference

### 1. Upload & Evaluate Dataset
- **Endpoint:** `POST /api/ml/upload`
- **Content-Type:** `multipart/form-data`
- **Form Field:** `file` (`.arff` file, max 50 MB)
- **Response (`200 OK`):**
  ```json
  {
    "bestAlgorithm": "SVM",
    "bestAccuracy": 77.34,
    "correctInstances": 594,
    "totalInstances": 768,
    "allResults": {
      "Naive Bayes": 75.39,
      "3-KNN": 72.14,
      "5-KNN": 73.18,
      "J48": 73.83,
      "Random Forest": 75.78,
      "Logistic Regression": 77.21,
      "Perceptron": 75.39,
      "SVM": 77.34,
      "AdaBoost": 74.35,
      "Linear Regression": 77.34
    },
    "attributes": [
      {
        "name": "preg",
        "numeric": true,
        "nominalValues": [],
        "minValue": 0.0,
        "maxValue": 17.0,
        "integerOnly": true
      }
    ]
  }
  ```

### 2. Fetch Sample Row from Loaded Dataset
- **Endpoint:** `GET /api/ml/sample`
- **Response (`200 OK`):**
  ```json
  {
    "rowIndex": 163,
    "actualClass": "tested_negative",
    "values": {
      "preg": "0",
      "plas": "114",
      "pres": "80",
      "skin": "34",
      "insu": "285",
      "mass": "44.2",
      "pedi": "0.167",
      "age": "27"
    }
  }
  ```

### 3. Predict Class Label for a New Instance
- **Endpoint:** `POST /api/ml/predict`
- **Optional Query Parameter:** `algorithm` (e.g., `?algorithm=Naive%20Bayes`; defaults to the highest-accuracy model if omitted)
- **Content-Type:** `application/json`
- **Request Body:** Key-value map of feature attribute names to string values.
- **Response (`200 OK`):**
  ```json
  {
    "prediction": "tested_positive",
    "algorithm": "SVM"
  }
  ```

---

## Getting Started

### Prerequisites
- **Java 17** (recommended) or newer
- **Maven 3.8+** (or IntelliJ IDEA with bundled Maven)

### Run with Maven
```bash
cd ml-tool
mvn spring-boot:run
```

### Build and Run Executable JAR
```bash
cd ml-tool
mvn clean package -DskipTests
java -jar target/ml-tool-1.0.0.jar
```

### Run in IntelliJ IDEA
1. Open `ml-tool/pom.xml` as a Maven project (or right-click `ml-tool/pom.xml` → **Add as Maven Project**).
2. Set Project SDK to **Java 17** (`File → Project Structure → Project → SDK`).
3. Run `MlToolApplication.main()`.
4. Open **`http://localhost:8080`** in your browser.

> **Important:** Always access the app through Spring Boot at `http://localhost:8080` rather than opening `index.html` directly via an IDE HTML preview server, so API requests to `/api/ml/*` reach the backend.
