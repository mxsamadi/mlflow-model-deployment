# End-to-End ML Model Deployment with MLflow, Docker & CI/CD

An educational MLOps project demonstrating the lifecycle of an insurance quote conversion model, from development and experiment tracking to model registration, automated testing, artifact delivery, and containerized REST API inference.

## Business objective

Estimate the probability that a customer accepts an insurance quote based on the offered premium, competitor premium, and customer tenure. Such predictions could support underwriting and pricing decisions. This project uses synthetic data and is not a validated commercial pricing system.

## Architecture

```mermaid
flowchart TD
    A[Synthetic quote data] --> B[Train logistic regression]
    B --> C[MLflow Tracking]
    C --> D[MLflow Model Registry]
    D --> E[Champion alias]
    E --> F[Local MLflow REST API]
    D --> G[Build Docker image from version 3]
    G --> H[Docker container REST API]
    I[Git push or pull request] --> J[GitHub Actions]
    J --> K[Generate data and run Pytest]
    K -->|Pass| L[Train and serialize model with Joblib]
    K -->|Fail| M[Stop workflow]
    L --> N[Upload downloadable artifact]
```

The GitHub Actions delivery workflow and the local MLflow deployment workflow are separate paths. The CI artifact is not automatically registered in MLflow or deployed into Docker.

## Technology stack

| Technology | Responsibility |
|---|---|
| Python, Pandas, NumPy | Data generation and preparation |
| Scikit-learn | Model training and preprocessing |
| MLflow Tracking | Experiment parameters, metrics and artifacts |
| MLflow Model Registry | Model versions and aliases |
| MLflow Serving | REST API inference |
| Pytest | Automated functional testing |
| GitHub Actions | Continuous integration and delivery |
| Joblib | Serialize the trained pipeline |
| Docker | Package and run the inference environment |
| Requests | HTTP inference client |

## Repository structure

```text
mlflow-model-deployment/
├── .github/workflows/ci.yml
├── data/quotes.csv
├── tests/test_model.py
├── generate_data.py
├── train.py
├── register_model.py
├── promote_model.py
├── build_model.py
├── predict.py
├── .gitignore
└── README.md
```

Local databases, model artifacts, caches and virtual environments are excluded from Git.

## 1. Data generation

`generate_data.py` generates 1,000 synthetic insurance quotes using a fixed random seed. The conversion target is sampled from a probability that depends on premium competitiveness and customer tenure.

| Feature | Meaning |
|---|---|
| premium | Offered insurance premium |
| competitor_premium | Competing insurance premium |
| tenure | Customer tenure |
| conversion | Binary target: accepted or not accepted |

The synthetic probability is generated using a logistic function of `-0.5 - 0.003 * (premium - competitor_premium) + 0.1 * tenure`. A more expensive quote reduces conversion probability, while longer tenure increases it by construction.

## 2. Model development and evaluation

`train.py` uses an 80/20 stratified train/test split and a scikit-learn pipeline containing StandardScaler and LogisticRegression. The scaler is fitted on training data only, and packaging it with the classifier ensures the same preprocessing is applied during inference.

Accuracy measures the fraction of correct classifications. ROC-AUC measures how well the model ranks positive cases above negative cases across classification thresholds.

| Experiment | Accuracy | ROC-AUC |
|---|---:|---:|
| Initial logistic regression | 0.75 | 0.8605 |
| Regularized logistic regression (C=0.1) | 0.75 | 0.8607 |

The difference in ROC-AUC is small and does not establish meaningful superiority. These metrics are based on synthetic data.

## 3. MLflow experiment tracking

MLflow Tracking records experiment runs, model parameters, evaluation metrics and trained model artifacts. The local tracking server uses SQLite for metadata. The model is logged with an input example, an inferred input/output signature and `predict_proba` as its pyfunc prediction method.

The signature documents the expected input schema and output structure. The logged pipeline contains both preprocessing and classification, reducing training-serving inconsistency.

## 4. Model registration and promotion

`register_model.py` registers a logged model under `quote_conversion`. The registry assigns version numbers, allowing different trained models to be identified independently of their source code.

`promote_model.py` assigns the `champion` alias to a selected version. Applications can reference this alias instead of hard-coding a version number. An already running inference service generally needs to be restarted or refreshed to load a newly assigned alias.

In the demonstration, version 2 was a duplicate registration of version 1; version 3 was retrained with C=0.1 and selected as champion. The promotion was manual and educational, not a formal approval process.

## 5. Local model serving

MLflow Serving exposes the trained pipeline as an HTTP service. The client sends a JSON request to `/invocations` and receives probabilities for both classes. The second probability represents conversion.

The tracking server (port 5000) manages experiment and registry information. The inference server (port 5001) handles prediction requests. These are different responsibilities.

## 6. Continuous integration (CI)

`tests/test_model.py` trains a small pipeline and checks that five input records produce five probabilities, all between zero and one.

GitHub Actions runs the test automatically on pushes and pull requests using a hosted Linux runner. It checks out the repository, installs Python and dependencies, generates synthetic data, and runs Pytest.

An intentionally incorrect assertion was pushed to demonstrate that the workflow detects failures. The assertion was then restored and the workflow passed.

These are functional smoke tests, not held-out model performance gates or tests of the registered artifact.

## 7. Continuous delivery (CD)

After successful tests, `build_model.py` trains a pipeline on the generated dataset and serializes it to `artifacts/model.joblib`. GitHub Actions uploads this file as the `quote-conversion-model` workflow artifact.

If testing fails, the subsequent packaging steps are skipped. This is a simplified continuous delivery exercise: a model artifact is produced automatically, but deployment to a live endpoint remains manual. The delivery script trains a separate model rather than exporting the registered MLflow model.

## 8. Docker containerization and deployment

MLflow's `build-docker` command packages a registered model, its dependencies and inference server into a Docker image. A Docker image is a packaged execution environment; a container is a running instance of that image.

The demonstrated image uses registered version 3. Docker maps host port 5002 to container port 8080. The container can serve the embedded model without contacting the local tracking server during inference.

The initial image occupied approximately 6.02 GB of local disk space; image-size optimization was outside the scope of this exercise.

## 9. Inference verification

A sample request with premium 1200, competitor premium 1400 and tenure 5 produced:

```json
{"predictions": [[0.351817517188065, 0.648182482811935]]}
```

Conversion probability: **64.82%**.

The local MLflow service and Docker container returned matching predictions for this sample. This confirms basic inference consistency, not comprehensive equivalence testing.

## Run locally (Windows PowerShell)

Prerequisites: Git, Python (3.14 was used in the demonstration), Docker Desktop for container serving. Dependency versions are not pinned in this introductory project.

```powershell
git clone https://github.com/mxsamadi/mlflow-model-deployment.git
cd mlflow-model-deployment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install mlflow scikit-learn pandas numpy requests pytest joblib
python generate_data.py
python -m pytest tests/ -v
```

Start the tracking server in a dedicated terminal:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

In another activated terminal:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python train.py
```

Open http://127.0.0.1:5000 to inspect the experiment. Update the model URI in `register_model.py` with the URI printed by your training run, then register it:

```powershell
python register_model.py
```

Update the version in `promote_model.py` to the newly registered version, then run:

```powershell
python promote_model.py
mlflow models serve -m "models:/quote_conversion@champion" -p 5001 --env-manager local
```

Set the URL in `predict.py` to `http://127.0.0.1:5001/invocations` and run it from another terminal.

To build and run a Docker image, use the actual version registered in your local registry (version 3 below is the original demonstration version):

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
mlflow models build-docker -m "models:/quote_conversion/3" -n quote-conversion-model
docker run --rm -p 127.0.0.1:5002:8080 --name quote-conversion-container quote-conversion-model
```

Set the URL in `predict.py` to `http://127.0.0.1:5002/invocations` and run:

```powershell
python predict.py
```

To stop the demonstration container, press Ctrl+C in its terminal or run `docker stop quote-conversion-container`.

## CI/CD workflow

See the [GitHub Actions runs](https://github.com/mxsamadi/mlflow-model-deployment/actions). A successful workflow trains and uploads a downloadable model artifact. The demonstrated CI/CD run completed in 34 seconds.

To build the delivery artifact locally:

```powershell
python build_model.py
```

## Scope and limitations

This is a hands-on learning project, not a production system. It uses synthetic data, local MLflow and Docker services, functional smoke tests, unpinned dependencies, and manual model promotion. The CI/CD pipeline does not deploy the Docker image, enforce held-out performance thresholds, or automatically register the delivered model. Production authentication, monitoring, cloud infrastructure, and formal governance are outside the project scope.

## Author

Max Samadi | [GitHub](https://github.com/mxsamadi)
