import { useEffect, useState } from "react";

import {
  Home,
  Upload,
  ScanSearch,
  FileText,
  Database,
  BrainCircuit,
  Sun,
  Search,
  Bell,
  Flame,
  ShieldCheck,
  Zap,
  Activity,
  Moon,
  Menu,
  X,
  CheckCircle,
  AlertTriangle,
  Thermometer,
  Gauge,
  Target,
  Crosshair,
  RefreshCw,
  BarChart3,
} from "lucide-react";

import "./App.css";

const API_URL = "http://127.0.0.1:8000";
const HOME_VALIDATION_ACCURACY = 0.909639;

const DATASET_CLASSES = [
  "bottom dirt",
  "break",
  "debris cover",
  "junction box heat",
  "hot cell",
  "shadow",
  "short circuit panel",
  "string short circuit",
  "substring open circuit",
  "healthy panel",
];

function toPercent(value) {
  const numeric = Number(value ?? 0);
  if (Number.isNaN(numeric)) return 0;
  return numeric > 1 ? numeric : numeric * 100;
}

function formatPercent(value) {
  const numeric = Number(value ?? 0);
  if (Number.isNaN(numeric)) return "0.00%";
  const percent = numeric > 1 ? numeric : numeric * 100;
  return `${percent.toFixed(2)}%`;
}

function normalizeProbabilityEntries(probabilities) {
  if (Array.isArray(probabilities)) {
    return probabilities
      .map((item) => {
        const probability = Number(item.probability ?? item.confidence ?? 0);
        const confidence = toPercent(item.confidence ?? item.probability ?? 0);
        return {
          label: item.label || item.class || "Unknown",
          confidence,
          probability,
        };
      })
      .sort((a, b) => b.probability - a.probability);
  }

  if (probabilities && typeof probabilities === "object") {
    return Object.entries(probabilities)
      .map(([label, value]) => ({
        label,
        confidence: toPercent(value),
        probability: Number(value),
      }))
      .sort((a, b) => b.probability - a.probability);
  }

  return [];
}

function App() {
  const [activePage, setActivePage] = useState("Home");
  const [darkMode, setDarkMode] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const menuItems = [
    { name: "Home", icon: Home },
    { name: "Upload Image", icon: Upload },
    { name: "Analyze", icon: ScanSearch },
    { name: "Results", icon: Activity },
    { name: "Report", icon: FileText },
    { name: "Dataset Info", icon: Database },
    { name: "Model Performance", icon: BrainCircuit },
  ];

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const validMime = file.type.startsWith("image/");
    const validExtension = /\.(png|jpe?g|tif|tiff|webp|jfif)$/i.test(file.name);

    if (!validMime && !validExtension) {
      setError("Please select a valid thermal image.");
      return;
    }

    setSelectedFile(file);
    setAnalysis(null);
    setError("");

    const imageURL = URL.createObjectURL(file);
    setPreview(imageURL);
    setActivePage("Upload Image");
  };

  const analyzeImage = async () => {
    if (!selectedFile) {
      setError("Please upload a thermal image first.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Backend analysis failed.");

      const prediction = data.prediction || {};
      const predictionClass = prediction.class || prediction.label || data.analysis?.predicted_class || "Unknown";
      const predictionConfidence = Number(prediction.confidence ?? data.confidence ?? data.analysis?.confidence ?? 0);
      const normalizedProbabilities = normalizeProbabilityEntries(data.probabilities ?? data.class_probabilities ?? {});

      const normalizedAnalysis = {
        ...data.analysis,
        filename: data.filename || selectedFile.name,
        predicted_class: predictionClass,
        prediction: predictionClass,
        confidence: toPercent(predictionConfidence),
        class_probabilities: normalizedProbabilities,
        recommendation:
          data.analysis?.recommendation ||
          "Inspect the affected module and verify electrical condition before scheduled maintenance.",
        severity: data.analysis?.severity || "Not determined by classification model",
        model: data.model?.name || "ResNet-18",
        checkpoint: data.model?.checkpoint || "solar_resnet18_best.pth",
        dataset: data.dataset || "PVF-10",
        image_width: data.image?.width ?? null,
        image_height: data.image?.height ?? null,
        processing_time: data.processing_time ?? null,
      };

      setAnalysis(normalizedAnalysis);
      setActivePage("Results");
    } catch (err) {
      console.error("Analysis error:", err);
      setError(err.message || "Could not connect to the AI backend. Make sure FastAPI is running on port 8000.");
    } finally {
      setLoading(false);
    }
  };

  const navigate = (page) => {
    setActivePage(page);
    setSidebarOpen(false);
    setError("");
  };

  return (
    <div className={darkMode ? "app dark" : "app light"}>
      <aside className={sidebarOpen ? "sidebar open" : "sidebar"}>
        <div className="logo-section">
          <div className="logo-icon">
            <Sun size={25} />
          </div>

          <div>
            <h2>
              SolarGuard <span>AI</span>
            </h2>
            <p>Thermal Fault Detection</p>
          </div>

          <button className="mobile-close" onClick={() => setSidebarOpen(false)}>
            <X size={20} />
          </button>
        </div>

        <nav>
          {menuItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.name}
                className={activePage === item.name ? "nav-item active" : "nav-item"}
                onClick={() => navigate(item.name)}
              >
                <Icon size={19} />
                <span>{item.name}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="theme-switch">
            <button className={darkMode ? "theme-active" : ""} onClick={() => setDarkMode(true)}>
              <Moon size={15} /> Dark
            </button>
            <button className={!darkMode ? "theme-active" : ""} onClick={() => setDarkMode(false)}>
              <Sun size={15} /> Light
            </button>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <button className="mobile-menu" onClick={() => setSidebarOpen(true)}>
            <Menu size={22} />
          </button>

          <div className="search-box">
            <Search size={17} />
            <input placeholder="Search..." />
          </div>

          <div className="header-right">
            <button className="icon-button" aria-label="Notifications">
              <Bell size={18} />
            </button>

            <button
              className="icon-button"
              onClick={() => setDarkMode(!darkMode)}
              aria-label={darkMode ? "Switch to light mode" : "Switch to dark mode"}
              title={darkMode ? "Switch to light mode" : "Switch to dark mode"}
            >
              {darkMode ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>

        <section className="content">
          {activePage === "Home" && <HomePage navigate={navigate} />}
          {activePage === "Upload Image" && (
            <UploadPage
              preview={preview}
              selectedFile={selectedFile}
              handleFileChange={handleFileChange}
              analyzeImage={analyzeImage}
              loading={loading}
              error={error}
            />
          )}
          {activePage === "Analyze" && (
            <AnalyzePage
              preview={preview}
              selectedFile={selectedFile}
              analyzeImage={analyzeImage}
              loading={loading}
              error={error}
            />
          )}
          {activePage === "Results" && <ResultsPage analysis={analysis} preview={preview} />}
          {activePage === "Report" && <ReportPage analysis={analysis} />}
          {activePage === "Dataset Info" && <DatasetPage />}
          {activePage === "Model Performance" && <ModelPage />}
        </section>
      </main>
    </div>
  );
}

function HomePage({ navigate }) {
  return (
    <>
      <section className="hero">
        <div className="hero-content">
          <div className="ai-badge">
            <span></span>
            THERMAL AI SYSTEM
          </div>

          <h1>
            Solar Panel Fault
            <br />
            <span>Using Thermal Images</span>
          </h1>

          <p>Classify photovoltaic panel defects from thermal imagery using the trained ResNet-18 model.</p>

          <div className="hero-buttons">
            <button className="primary-button" onClick={() => navigate("Upload Image")}>
              <Upload size={18} /> Upload Thermal Image
            </button>
            <button className="secondary-button" onClick={() => navigate("Results")}>
              View Results
            </button>
          </div>
        </div>

        <div className="solar-visual">
          <div className="sun-glow"></div>
          <div className="thermal-panel">
            <div className="panel-grid">
              {Array.from({ length: 36 }).map((_, i) => (
                <div key={i} className={`thermal-cell cell-${i}`}></div>
              ))}
            </div>
            <div className="hotspot">
              <Flame size={20} />
            </div>
          </div>
          <div className="detected-badge">
            <span></span>
            Thermal Anomaly
          </div>
        </div>
      </section>

      <div className="feature-grid">
        <FeatureCard icon={<BrainCircuit />} title="Thermal Analysis" description="Classify the panel condition from thermal image patterns." />
        <FeatureCard icon={<Flame />} title="Fault Classification" description="Identify the most likely PV defect from 10 classes." />
        <FeatureCard icon={<Zap />} title="Fast Processing" description="Model inference runs locally with optimized startup loading." />
        <FeatureCard icon={<ShieldCheck />} title="Preventive Maintenance" description="Support inspection decisions based on model confidence and class probabilities." />
      </div>

      <div className="section-heading">
        <div>
          <h2>System Overview</h2>
          <p>Research-grade photovoltaic inspection pipeline</p>
        </div>
      </div>

      <div className="stats-grid">
        <StatCard title="Model" value="ResNet-18" change="Ready" icon={<BrainCircuit />} />
        <StatCard title="Classes" value="10" change="PVF-10" icon={<Database />} />
        <StatCard title="Validation Accuracy" value={formatPercent(HOME_VALIDATION_ACCURACY)} change="Best" icon={<Gauge />} />
        <StatCard title="Backend" value="Online" change="8000" icon={<Activity />} />
      </div>
    </>
  );
}

function UploadPage({ preview, selectedFile, handleFileChange, analyzeImage, loading, error }) {
  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          THERMAL IMAGE INPUT
        </div>

        <h1>Upload Thermal Image</h1>
        <p>Upload a thermal image for solar panel defect classification.</p>
      </div>

      <div className="upload-card">
        <label className="upload-zone">
          <Upload size={42} />
          <h2>{selectedFile ? selectedFile.name : "Choose Thermal Image"}</h2>
          <p>
            Click here to select a thermal image
            <br />
            PNG, JPG, JPEG, TIFF, WEBP, or JFIF
          </p>
          <input type="file" accept="image/png,image/jpeg,image/jpg,image/tiff,image/webp,image/jfif" onChange={handleFileChange} hidden />
        </label>

        {preview && (
          <div className="preview-section">
            <div className="preview-header">
              <div>
                <h2>Image Preview</h2>
                <p>Uploaded thermal image</p>
              </div>
              <span className="status-badge">
                <CheckCircle size={16} /> Uploaded
              </span>
            </div>

            <img src={preview} alt="Thermal preview" className="uploaded-image" />

            <button className="primary-button analysis-button" onClick={analyzeImage} disabled={loading}>
              <BrainCircuit size={19} />
              {loading ? "Analyzing Thermal Image..." : "Run AI Analysis"}
            </button>
          </div>
        )}

        {error && (
          <div className="error-box">
            <AlertTriangle size={18} /> {error}
          </div>
        )}
      </div>
    </div>
  );
}

function AnalyzePage({ preview, selectedFile, analyzeImage, loading, error }) {
  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          AI ANALYSIS PIPELINE
        </div>

        <h1>Thermal Image Analysis</h1>
        <p>Process the uploaded image and classify the panel condition with the trained model.</p>
      </div>

      <div className="analysis-card">
        {preview ? (
          <img src={preview} alt="Thermal" className="analysis-image" />
        ) : (
          <div className="empty-state">
            <Thermometer size={45} />
            <h2>No thermal image uploaded</h2>
            <p>Upload an image first.</p>
          </div>
        )}

        <div className="analysis-info">
          <h2>AI Fault Detection</h2>

          <div className="pipeline">
            <PipelineStep number="01" title="Image Loaded" done={Boolean(selectedFile)} />
            <PipelineStep number="02" title="Preprocessing" done={Boolean(selectedFile)} />
            <PipelineStep number="03" title="Model Inference" done={Boolean(selectedFile) && !loading} />
            <PipelineStep number="04" title="Classification" done={false} />
          </div>

          <button className="primary-button" onClick={analyzeImage} disabled={!selectedFile || loading}>
            <BrainCircuit size={19} />
            {loading ? "Running Analysis..." : "Run AI Analysis"}
          </button>

          {error && (
            <div className="error-box">
              <AlertTriangle size={18} /> {error}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function PipelineStep({ number, title, done }) {
  return (
    <div className="pipeline-step">
      <div className={done ? "step-number done" : "step-number"}>{done ? <CheckCircle size={18} /> : number}</div>
      <span>{title}</span>
    </div>
  );
}

function ResultsPage({ analysis, preview }) {
  if (!analysis) {
    return (
      <div className="empty-page">
        <Activity size={50} />
        <h1>No Analysis Results</h1>
        <p>Upload a thermal image and run the analysis first.</p>
      </div>
    );
  }

  const predictedClass = analysis.predicted_class || analysis.prediction || "Unknown";
  const confidence = Number(analysis.confidence ?? 0);
  const probabilities = Array.isArray(analysis.class_probabilities) ? analysis.class_probabilities : [];
  const severity = analysis.severity || "Not determined by classification model";
  const modelName = analysis.model || "ResNet-18";
  const datasetName = analysis.dataset || "PVF-10";
  const imageDimensions = analysis.image_width && analysis.image_height ? `${analysis.image_width} × ${analysis.image_height}` : "112 × 112";
  const processingTime = analysis.processing_time ? `${Number(analysis.processing_time).toFixed(2)} s` : "N/A";

  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          ANALYSIS RESULT
        </div>

        <h1>Thermal Fault Detection Results</h1>
        <p>Results generated with the trained ResNet-18 model.</p>
      </div>

      <div className="results-grid">
        <div className="result-image-card">
          {preview ? <img src={preview} alt="Analyzed thermal" className="result-image" /> : <div className="empty-state"><Thermometer size={40} /><p>No preview available</p></div>}
        </div>

        <div className="result-card">
          <div className="result-icon">
            {severity === "Not determined by classification model" ? <CheckCircle /> : <AlertTriangle />}
          </div>

          <p>Predicted Class</p>
          <h2>{predictedClass}</h2>

          <div className="result-row">
            <span>Severity</span>
            <strong>{severity}</strong>
          </div>

          <div className="result-row">
            <span>Model Confidence</span>
            <strong>{formatPercent(confidence)}</strong>
          </div>

          <div className="result-row">
            <span>Model</span>
            <strong>{modelName}</strong>
          </div>

          <div className="result-row">
            <span>Dataset</span>
            <strong>{datasetName}</strong>
          </div>

          <div className="result-row">
            <span>Image Dimensions</span>
            <strong>{imageDimensions}</strong>
          </div>

          <div className="result-row">
            <span>Processing Time</span>
            <strong>{processingTime}</strong>
          </div>
        </div>
      </div>

      {probabilities.length > 0 && (
        <div className="research-card probability-card">
          <h2>Class Probabilities</h2>
          <div className="probability-list">
            {probabilities.map((item) => (
              <div key={item.label} className="probability-row">
                <div className="probability-labels">
                  <span>{item.label}</span>
                  <strong>{formatPercent(item.confidence)}</strong>
                </div>
                <div className="probability-bar-track">
                  <div className="probability-bar" style={{ width: `${Number(item.confidence ?? 0)}%` }}></div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {analysis.recommendation && (
        <div className="research-card">
          <h2>Inspection Recommendation</h2>
          <p>{analysis.recommendation}</p>
        </div>
      )}
    </div>
  );
}

function ReportPage({ analysis }) {
  const [overallTestAccuracy, setOverallTestAccuracy] = useState(null);

  useEffect(() => {
    let ignore = false;

    fetch(`${API_URL}/model-performance`)
      .then((response) => {
        if (!response.ok) throw new Error("Model evaluation unavailable");
        return response.json();
      })
      .then((data) => {
        if (!ignore) setOverallTestAccuracy(data.evaluation?.accuracy ?? null);
      })
      .catch(() => {
        if (!ignore) setOverallTestAccuracy(null);
      });

    return () => {
      ignore = true;
    };
  }, []);

  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          INSPECTION REPORT
        </div>

        <h1>Thermal Inspection Report</h1>
        <p>Summary of the latest model-backed PV analysis.</p>
      </div>

      <div className="report-card">
        {analysis ? (
          <>
            <div className="report-title">
              <FileText size={28} />
              <h2>SolarGuard AI Thermal Image Fault Detection Report</h2>
            </div>

            <div className="report-grid">
              <ReportItem label="Filename" value={analysis.filename || "—"} />
              <ReportItem label="Image Dimensions" value={analysis.image_width && analysis.image_height ? `${analysis.image_width} × ${analysis.image_height}` : "112 × 112"} />
              <ReportItem label="Predicted Fault" value={analysis.predicted_class || "—"} />
              <ReportItem label="Image Confidence" value={formatPercent(analysis.confidence ?? 0)} />
              <ReportItem label="Model" value={analysis.model || "ResNet-18"} />
              <ReportItem label="Checkpoint" value={analysis.checkpoint || "solar_resnet18_best.pth"} />
              <ReportItem label="Dataset" value={analysis.dataset || "PVF-10"} />
              <ReportItem label="Input" value="Thermal Infrared Image" />
              <ReportItem label="Overall Test Accuracy" value={overallTestAccuracy == null ? "Unavailable" : formatPercent(overallTestAccuracy)} />
              <ReportItem label="Severity" value={analysis.severity || "Not determined by classification model"} />
            </div>

            <div className="recommendation">
              <h3>Suggested Maintenance Action</h3>
              <p>{analysis.recommendation || "Review the module condition and verify the electrical state before maintenance."}</p>
            </div>

            <div className="recommendation">
              <h3>Disclaimer</h3>
              <p>AI classification is intended to support inspection and should not replace qualified electrical or maintenance assessment.</p>
            </div>
          </>
        ) : (
          <div className="empty-state">
            <FileText size={45} />
            <h2>No report available</h2>
            <p>Run an analysis to generate the report.</p>
          </div>
        )}
      </div>
    </div>
  );
}

function ReportItem({ label, value }) {
  return (
    <div className="report-item">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function DatasetPage() {
  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          RESEARCH DATA
        </div>

        <h1>Dataset Information</h1>
        <p>PVF-10 thermal image dataset used for photovoltaic fault classification.</p>
      </div>

      <div className="info-grid">
        <InfoCard title="Dataset" value="PVF-10" />
        <InfoCard title="Image Type" value="Thermal Infrared" />
        <InfoCard title="Classes" value="10" />
        <InfoCard title="Training Images" value="5,025" />
        <InfoCard title="Test Images" value="554" />
        <InfoCard title="Total" value="5,579" />
      </div>

      <div className="research-card">
        <h2>Actual PVF-10 Fault Classes</h2>
        <div className="class-list">
          {DATASET_CLASSES.map((item) => (
            <span key={item} className="class-chip">
              {item}
            </span>
          ))}
        </div>
      </div>

      <div className="research-card">
        <h2>Evaluation Protocol</h2>
        <p>The test set is kept separate for final evaluation and is not used for training. Model metrics should be reported from the held-out test set only.</p>
      </div>
    </div>
  );
}

function InfoCard({ title, value }) {
  return (
    <div className="info-card">
      <Database size={25} />
      <p>{title}</p>
      <h2>{value}</h2>
    </div>
  );
}

function ModelPage() {
  const [performanceData, setPerformanceData] = useState(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    let ignore = false;

    const loadPerformanceData = async () => {
      try {
        const response = await fetch(`${API_URL}/model-performance`);
        if (!response.ok) throw new Error("Model performance data unavailable");
        const data = await response.json();
        if (!ignore) setPerformanceData(data);
      } catch {
        if (!ignore) setUnavailable(true);
      }
    };

    loadPerformanceData();
    return () => {
      ignore = true;
    };
  }, []);

  if (unavailable) {
    return (
      <div className="page-container">
        <div className="page-header">
          <div className="ai-badge"><span></span>MODEL EVALUATION</div>
          <h1>Model Performance</h1>
          <p>Metrics from the trained and evaluated PV fault classification model.</p>
        </div>
        <div className="error-box" role="alert">
          <AlertTriangle size={18} />
          Model performance data is currently unavailable. Make sure the FastAPI backend is running.
        </div>
      </div>
    );
  }

  if (!performanceData) {
    return <div className="page-container"><p className="performance-loading">Loading model performance data...</p></div>;
  }

  const { evaluation, training_history: history } = performanceData;
  const classNames = Array.isArray(evaluation.class_names) ? evaluation.class_names : [];
  const matrix = Array.isArray(evaluation.confusion_matrix) ? evaluation.confusion_matrix : [];
  const classificationReport = evaluation.classification_report || {};
  const classCount = classNames.length;
  const reportForClass = (className) => {
    const target = normalizeClassName(className).toLowerCase();
    const entry = Object.entries(classificationReport).find(([name]) => normalizeClassName(name).toLowerCase() === target);
    return entry?.[1] || {};
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div className="ai-badge">
          <span></span>
          MODEL EVALUATION
        </div>

        <h1>Model Performance</h1>
        <p>Metrics from the trained and evaluated PV fault classification model.</p>
      </div>

      <div className="metrics-grid">
        <MetricCard label="Accuracy" value={formatPercent(evaluation.accuracy)} />
        <MetricCard label="Precision" value={formatPercent(evaluation.precision)} />
        <MetricCard label="Recall" value={formatPercent(evaluation.recall)} />
        <MetricCard label="F1 Score" value={formatPercent(evaluation.f1)} />
        <MetricCard label="Test Images" value={String(evaluation.test_images)} />
        <MetricCard label="Number of Classes" value={String(classCount)} />
        <MetricCard label="Model" value={evaluation.model} />
        <MetricCard label="Dataset" value={evaluation.dataset} />
      </div>

      <div className="research-card">
        <h2>Validation and Test Accuracy</h2>
        <div className="accuracy-comparison">
          <div><span>Best validation accuracy</span><strong>{formatPercent(evaluation.validation_accuracy)}</strong></div>
          <div><span>Final held-out test accuracy</span><strong>{formatPercent(evaluation.accuracy)}</strong></div>
        </div>
      </div>

      <div className="research-card">
        <h2>Training History</h2>
        <div className="history-grid">
          <HistoryChart title="Training vs Validation Accuracy" epochs={history.epoch} series={[
            { name: "Training accuracy", values: history.train_accuracy, color: "#f59e0b" },
            { name: "Validation accuracy", values: history.validation_accuracy, color: "#34d399" },
          ]} />
          {Array.isArray(history.train_loss) && Array.isArray(history.validation_loss) && (
            <HistoryChart title="Training vs Validation Loss" epochs={history.epoch} series={[
              { name: "Training loss", values: history.train_loss, color: "#f97316" },
              { name: "Validation loss", values: history.validation_loss, color: "#60a5fa" },
            ]} />
          )}
        </div>
        <div className="performance-table-wrap">
          <table className="performance-table history-table">
            <thead><tr><th>Epoch</th><th>Training loss</th><th>Validation loss</th><th>Training accuracy</th><th>Validation accuracy</th></tr></thead>
            <tbody>
              {(history.epoch || []).map((epoch, index) => (
                <tr key={epoch}>
                  <th scope="row">{epoch}</th>
                  <td>{history.train_loss?.[index]?.toFixed(6) ?? "—"}</td>
                  <td>{history.validation_loss?.[index]?.toFixed(6) ?? "—"}</td>
                  <td>{history.train_accuracy?.[index]?.toFixed(4) ?? "—"}%</td>
                  <td>{history.validation_accuracy?.[index]?.toFixed(4) ?? "—"}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="research-card">
        <h2>Confusion Matrix</h2>
        <p className="table-note">Rows are actual classes; columns are predicted classes. Class order follows evaluation_results.json.</p>
        <div className="performance-table-wrap">
          <table className="performance-table confusion-table">
            <caption>Actual and predicted class counts</caption>
            <thead>
              <tr><th scope="col">Actual / Predicted</th>{classNames.map((name) => <th scope="col" key={name} title={normalizeClassName(name)}>{normalizeClassName(name)}</th>)}</tr>
            </thead>
            <tbody>
              {classNames.map((name, rowIndex) => (
                <tr key={name}>
                  <th scope="row" title={normalizeClassName(name)}>{normalizeClassName(name)}</th>
                  {(matrix[rowIndex] || []).map((value, columnIndex) => (
                    <td key={`${rowIndex}-${columnIndex}`} style={{ backgroundColor: `rgba(245, 158, 11, ${value ? 0.08 + (value / Math.max(...matrix.flat(), 1)) * 0.35 : 0.025})` }}>{value}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="research-card">
        <h2>Class-wise Performance</h2>
        <div className="performance-table-wrap">
          <table className="performance-table">
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>Support</th></tr></thead>
            <tbody>
              {classNames.map((name) => {
                const report = reportForClass(name);
                return <tr key={name}><th scope="row">{normalizeClassName(name)}</th><td>{formatPercent(report.precision)}</td><td>{formatPercent(report.recall)}</td><td>{formatPercent(report["f1-score"])}</td><td>{report.support ?? "—"}</td></tr>;
              })}
            </tbody>
          </table>
        </div>
        <p className="table-note">String Short Circuit has only 7 test images, so its class-wise metrics should be interpreted with caution.</p>
      </div>

      <div className="research-card">
        <h2>Dataset and Model Information</h2>
        <div className="performance-info-grid">
          <InfoCard title="Dataset" value={evaluation.dataset} />
          <InfoCard title="Input size" value="112 × 112" />
          <InfoCard title="Model" value={evaluation.model} />
          <InfoCard title="Number of classes" value={String(classCount)} />
          <InfoCard title="Test samples" value={String(evaluation.test_images)} />
          <InfoCard title="Evaluation type" value="Held-out test set" />
          <InfoCard title="Device used during evaluation" value="CPU" />
        </div>
      </div>

      <div className="research-card">
        <h2>Research Transparency</h2>
        <p>Final test metrics are calculated on the held-out PVF-10 test set. The test set was not used during model training.</p>
        <p className="transparency-caution">Note: The String Short Circuit class contains only 7 test images. Therefore, its class-wise performance metrics should be interpreted with caution.</p>
      </div>
    </div>
  );
}

function normalizeClassName(name) {
  return String(name).replace(/^\d+\s*/, "").replace(/\b\w/g, (character) => character.toUpperCase());
}

function HistoryChart({ title, epochs = [], series }) {
  const validSeries = series.filter((item) => Array.isArray(item.values) && item.values.length > 0);
  if (validSeries.length === 0) return null;

  const allValues = validSeries.flatMap((item) => item.values.map(Number));
  const minValue = Math.min(...allValues);
  const maxValue = Math.max(...allValues);
  const isAccuracy = title.toLowerCase().includes("accuracy");
  const rangeMin = isAccuracy ? 0 : Math.min(0, minValue);
  const rangeMax = isAccuracy ? 100 : maxValue + (maxValue - rangeMin || 1) * 0.08;
  const plot = { left: 42, right: 612, top: 12, bottom: 150 };
  const xPosition = (index, length) => plot.left + (length <= 1 ? (plot.right - plot.left) / 2 : (index / (length - 1)) * (plot.right - plot.left));
  const yPosition = (value) => plot.bottom - ((Number(value) - rangeMin) / (rangeMax - rangeMin || 1)) * (plot.bottom - plot.top);

  return (
    <div className="history-chart">
      <h3>{title}</h3>
      <div className="chart-legend">{validSeries.map((item) => <span key={item.name}><i style={{ backgroundColor: item.color }} />{item.name}</span>)}</div>
      <svg className="history-line-chart" viewBox="0 0 640 190" role="img" aria-label={title}>
        {[0, 0.5, 1].map((fraction) => {
          const y = plot.bottom - fraction * (plot.bottom - plot.top);
          const label = rangeMin + fraction * (rangeMax - rangeMin);
          return <g key={fraction}><line x1={plot.left} x2={plot.right} y1={y} y2={y} className="chart-gridline" /><text x="36" y={y - 4} textAnchor="end" className="chart-axis-label">{isAccuracy ? `${label.toFixed(0)}%` : label.toFixed(2)}</text></g>;
        })}
        {validSeries.map((item) => {
          const points = item.values.map((value, index) => `${xPosition(index, item.values.length)},${yPosition(value)}`).join(" ");
          return <g key={item.name}>
            <polyline points={points} fill="none" stroke={item.color} strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
            {item.values.map((value, index) => <circle key={`${item.name}-${index}`} cx={xPosition(index, item.values.length)} cy={yPosition(value)} r="3.5" fill={item.color}><title>{`Epoch ${epochs[index] ?? index + 1}: ${value}`}</title></circle>)}
          </g>;
        })}
        {(epochs || []).map((epoch, index) => (index === 0 || index === epochs.length - 1 || index === Math.floor((epochs.length - 1) / 2)) && (
          <text key={epoch} x={xPosition(index, epochs.length)} y="176" textAnchor="middle" className="chart-axis-label">{epoch}</text>
        ))}
        <text x="327" y="188" textAnchor="middle" className="chart-axis-label">Epoch</text>
      </svg>
    </div>
  );
}

function MetricCard({ label, value }) {
  const icons = {
    Accuracy: Target,
    Precision: Crosshair,
    Recall: RefreshCw,
    "F1 Score": BarChart3,
  };
  const Icon = icons[label] || BrainCircuit;

  return (
    <div className="metric-card">
      <Icon size={24} />
      <p>{label}</p>
      <h2>{value}</h2>
    </div>
  );
}

function FeatureCard({ icon, title, description }) {
  return (
    <div className="feature-card">
      <div className="feature-icon">{icon}</div>
      <div>
        <h3>{title}</h3>
        <p>{description}</p>
      </div>
    </div>
  );
}

function StatCard({ title, value, change, icon }) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <div className="stat-icon">{icon}</div>
        <span className="positive">{change}</span>
      </div>

      <p>{title}</p>
      <h2>{value}</h2>
    </div>
  );
}

export default App;
