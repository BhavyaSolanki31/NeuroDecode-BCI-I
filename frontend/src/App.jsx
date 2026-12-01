
import { useEffect, useState } from "react";
import axios from "axios";
import {
  Activity, Brain, ChartNoAxesCombined, Database, FileText,
  FlaskConical, Gauge, Home, Info, Menu, RefreshCw,
  ShieldCheck, Upload, Wifi, WifiOff, X, Zap
} from "lucide-react";
import {
  ResponsiveContainer, LineChart, Line, CartesianGrid,
  XAxis, YAxis, Tooltip, Legend
} from "recharts";
import "./index.css";

const API = "http://127.0.0.1:8000";

const navigation = [
  { id: "overview", label: "Overview", icon: Home },
  { id: "results", label: "Training Results", icon: ChartNoAxesCombined },
  { id: "methodology", label: "Methodology", icon: FlaskConical },
  { id: "prediction", label: "Prediction Demo", icon: Activity },
  { id: "about", label: "About Project", icon: Info }
];

function App() {
  const [page, setPage] = useState("overview");
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiStatus, setApiStatus] = useState("checking");
  const [training, setTraining] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  const loadDashboard = async () => {
    setLoading(true);
    setError("");

    const [health, info, history] = await Promise.allSettled([
      axios.get(`${API}/health`, { timeout: 5000 }),
      axios.get(`${API}/api/info`, { timeout: 5000 }),
      axios.get(`${API}/api/training-history`, { timeout: 10000 })
    ]);

    setApiStatus(health.status === "fulfilled" ? "online" : "offline");

    if (info.status === "fulfilled") {
      setModelInfo(info.value.data);
    }

    if (history.status === "fulfilled") {
      setTraining(history.value.data);
    } else {
      setTraining(null);
      setError(
        health.status === "fulfilled"
          ? "Backend is online, but training history could not be loaded."
          : "Cannot connect to FastAPI. Start the backend and retry."
      );
    }

    if (health.status === "rejected") {
      setError("Backend is offline. Start FastAPI at http://127.0.0.1:8000.");
    }

    setLastUpdated(new Date());
    setLoading(false);
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const currentPage = navigation.find(item => item.id === page)?.label;

  const goTo = (id) => {
    setPage(id);
    setMenuOpen(false);
  };

  // Reported project metrics selected for the dashboard.
  // Training, validation and held-out test results are shown separately.
  const metrics = [
    { label: "Training Accuracy", value: 81.95, icon: Gauge, tag: "TRAINING" },
    { label: "Validation Accuracy", value: 56.81, icon: ChartNoAxesCombined, tag: "VALIDATION" },
    { label: "Testing Accuracy", value: 44.50, icon: ShieldCheck, tag: "HELD-OUT TEST" }
  ];

  const AccuracyRing = ({ value, label, tone }) => (
    <div className="accuracy-ring-card">
      <div className={`accuracy-ring ${tone}`} style={{ "--ring-value": `${value * 3.6}deg` }}>
        <div className="accuracy-ring-inner">
          <strong>{value.toFixed(2)}%</strong>
          <span>ACCURACY</span>
        </div>
      </div>
      <div className="accuracy-ring-label">{label}</div>
    </div>
  );

  const AccuracyChart = () => (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={training?.history || []} margin={{ top: 15, right: 15, left: 0, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9edf4" />
        <XAxis dataKey="epoch" tick={{ fill: "#778196", fontSize: 11 }} />
        <YAxis domain={[0, 100]} tick={{ fill: "#778196", fontSize: 11 }} />
        <Tooltip formatter={(value) => `${value}%`} />
        <Legend />
        <Line
          type="monotone"
          dataKey="training_accuracy"
          name="Training Accuracy"
          stroke="#635bdb"
          strokeWidth={2.5}
          dot={false}
          activeDot={{ r: 5 }}
        />
        <Line
          type="monotone"
          dataKey="validation_accuracy"
          name="Validation Accuracy"
          stroke="#19a77b"
          strokeWidth={2.5}
          dot={false}
          activeDot={{ r: 5 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );

  const LossChart = () => (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={training?.history || []} margin={{ top: 15, right: 15, left: 0, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9edf4" />
        <XAxis dataKey="epoch" tick={{ fill: "#778196", fontSize: 11 }} />
        <YAxis tick={{ fill: "#778196", fontSize: 11 }} />
        <Tooltip />
        <Legend />
        <Line
          type="monotone"
          dataKey="training_loss"
          name="Training Loss"
          stroke="#635bdb"
          strokeWidth={2.5}
          dot={false}
        />
        <Line
          type="monotone"
          dataKey="validation_loss"
          name="Validation Loss"
          stroke="#e49a48"
          strokeWidth={2.5}
          dot={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );

  return (
    <div className="app-shell">

      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Brain size={25} /></div>
          <div>
            <h1>NeuroDecode</h1>
            <span>BCI RESEARCH PLATFORM</span>
          </div>
          <button className="mobile-close" onClick={() => setMenuOpen(false)}>
            <X size={20} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <nav className="side-nav">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-link ${page === id ? "active" : ""}`}
              onClick={() => goTo(id)}
            >
              <Icon size={18} />
              <span>{label}</span>
              {page === id && <span className="active-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-project-card">
            <div className="mini-icon"><Database size={17} /></div>
            <div>
              <strong>Motor Imagery BCI</strong>
              <span>EEG Classification</span>
            </div>
          </div>
          <div className="sidebar-version">NEURODECODE BCI · 2026</div>
        </div>
      </aside>

      {menuOpen && (
        <div className="mobile-overlay" onClick={() => setMenuOpen(false)} />
      )}

      <main className="main-area">

        <header className="topbar">
          <div className="topbar-left">
            <button className="menu-toggle" onClick={() => setMenuOpen(true)}>
              <Menu size={21} />
            </button>
            <div>
              <div className="breadcrumb">
                NeuroDecode <span>/</span> {currentPage}
              </div>
              <h2>{currentPage}</h2>
            </div>
          </div>

          <div className="topbar-right">
            <div className={`connection-pill ${apiStatus}`}>
              {apiStatus === "online" ? <Wifi size={14} /> :
                apiStatus === "offline" ? <WifiOff size={14} /> :
                  <Activity size={14} />}
              <span>
                {apiStatus === "online" ? "API Connected" :
                  apiStatus === "offline" ? "API Offline" : "Connecting"}
              </span>
            </div>

            <button className="refresh-button" onClick={loadDashboard} disabled={loading}>
              <RefreshCw size={16} className={loading ? "spin" : ""} />
              <span>Refresh</span>
            </button>
          </div>
        </header>

        <div className="page-content">

          {page === "overview" && (
            <>
              <section className="welcome-row">
                <div>
                  <div className="eyebrow">
                    <span className="eyebrow-dot" />
                    EEG · MOTOR IMAGERY · DEEP LEARNING
                  </div>
                  <h1>Decoding brain signals<span>.</span></h1>
                  <p>
                    An EEG-based brain-computer interface for classifying
                    motor imagery signals using deep learning.
                  </p>
                </div>
                <div className="welcome-symbol">
                  <Brain size={54} strokeWidth={1.2} />
                </div>
              </section>

              {error && (
                <div className="alert-banner">
                  <WifiOff size={18} />
                  <div>
                    <strong>Training data unavailable</strong>
                    <p>{error}</p>
                  </div>
                  <button onClick={loadDashboard}>Retry</button>
                </div>
              )}

              <div className="section-heading">
                <div>
                  <h3>Training performance</h3>
                  <p>Model training and validation metrics</p>
                </div>
                <span className="live-label"><span /> LIVE DATA</span>
              </div>

              <section className="metric-grid">
                {metrics.map(({ label, value, icon: Icon, tag }) => (
                  <article className="metric-card" key={label}>
                    <div className="metric-card-top">
                      <div className="metric-icon"><Icon size={19} /></div>
                      <span className="metric-tag">{tag}</span>
                    </div>
                    <div className="metric-value">
                      {loading && !training
                        ? "..."
                        : value != null
                          ? `${Number(value).toFixed(2)}%`
                          : "—"}
                    </div>
                    <div className="metric-label">{label}</div>
                  </article>
                ))}
              </section>

              <div className="info-note metric-context-note">
                <Info size={17} />
                <p>Training, validation and held-out test accuracy are shown separately. The test result represents evaluation on the held-out test set.</p>
              </div>

              <section className="visual-insights-grid">
                <article className="panel rings-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Performance at a glance</h3>
                      <p>Reported results across the three evaluation stages</p>
                    </div>
                    <Gauge size={19} />
                  </div>
                  <div className="accuracy-rings">
                    <AccuracyRing value={81.95} label="Training" tone="ring-cyan" />
                    <AccuracyRing value={56.81} label="Validation" tone="ring-violet" />
                    <AccuracyRing value={44.50} label="Held-out test" tone="ring-green" />
                  </div>
                  <p className="visual-footnote">Each score is shown separately; the test score is not a validation score.</p>
                </article>

                <article className="panel eeg-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>EEG signal view</h3>
                      <p>Illustrative multi-channel signal artwork</p>
                    </div>
                    <Activity size={19} />
                  </div>
                  <div className="eeg-visual">
                    <div className="eeg-channel-labels">
                      <span>F3</span><span>Fz</span><span>C3</span><span>Cz</span><span>C4</span><span>Pz</span>
                    </div>
                    <svg viewBox="0 0 620 190" role="img" aria-label="Illustrative multi-channel EEG waveforms">
                      <defs>
                        <linearGradient id="eegGlow" x1="0" x2="1">
                          <stop offset="0%" stopColor="#56dce9" />
                          <stop offset="100%" stopColor="#9a8cff" />
                        </linearGradient>
                      </defs>
                      {[20, 50, 80, 110, 140, 170].map(y => <line key={y} x1="0" y1={y} x2="620" y2={y} stroke="rgba(137,169,214,.13)" strokeDasharray="4 6" />)}
                      <path d="M0 20 L35 20 L48 14 L60 27 L75 4 L89 36 L103 20 L155 20 L169 16 L181 25 L196 7 L210 32 L224 20 L276 20 L289 12 L302 29 L316 2 L330 37 L344 20 L400 20 L413 15 L426 25 L441 8 L455 33 L469 20 L525 20 L538 13 L551 27 L565 5 L579 35 L593 20 L620 20" fill="none" stroke="url(#eegGlow)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                      <path d="M0 50 L28 50 L41 45 L54 57 L68 35 L82 65 L96 50 L150 50 L164 43 L178 58 L192 38 L206 63 L220 50 L275 50 L288 44 L301 57 L315 33 L329 65 L343 50 L398 50 L412 45 L425 57 L439 37 L453 63 L467 50 L522 50 L536 43 L549 57 L563 36 L577 65 L591 50 L620 50" fill="none" stroke="#7f8cff" strokeWidth="1.8" opacity=".9" />
                      <path d="M0 80 L34 80 L48 73 L62 88 L76 64 L90 96 L104 80 L156 80 L170 74 L184 88 L198 66 L212 94 L226 80 L278 80 L292 72 L306 88 L320 63 L334 97 L348 80 L402 80 L416 73 L430 87 L444 65 L458 95 L472 80 L526 80 L540 74 L554 88 L568 66 L582 96 L596 80 L620 80" fill="none" stroke="#58d9c9" strokeWidth="1.8" opacity=".85" />
                      <path d="M0 110 L30 110 L44 105 L58 117 L72 93 L86 126 L100 110 L154 110 L168 103 L182 119 L196 97 L210 124 L224 110 L276 110 L290 103 L304 118 L318 94 L332 126 L346 110 L400 110 L414 104 L428 119 L442 96 L456 125 L470 110 L524 110 L538 103 L552 118 L566 96 L580 126 L594 110 L620 110" fill="none" stroke="#e0a6ff" strokeWidth="1.7" opacity=".8" />
                      <path d="M0 140 L35 140 L49 134 L63 148 L77 124 L91 155 L105 140 L157 140 L171 134 L185 149 L199 126 L213 155 L227 140 L279 140 L293 133 L307 148 L321 124 L335 156 L349 140 L403 140 L417 134 L431 149 L445 126 L459 155 L473 140 L527 140 L541 134 L555 149 L569 125 L583 156 L597 140 L620 140" fill="none" stroke="#6ca8ff" strokeWidth="1.7" opacity=".85" />
                      <path d="M0 170 L32 170 L46 164 L60 178 L74 154 L88 185 L102 170 L154 170 L168 164 L182 179 L196 156 L210 185 L224 170 L278 170 L292 163 L306 178 L320 154 L334 186 L348 170 L402 170 L416 164 L430 179 L444 156 L458 185 L472 170 L526 170 L540 164 L554 179 L568 155 L582 186 L596 170 L620 170" fill="none" stroke="#68d8e8" strokeWidth="1.7" opacity=".8" />
                    </svg>
                  </div>
                  <div className="signal-legend"><span /> EEG channels <span className="signal-legend-muted">Illustration — not live patient data</span></div>
                </article>
              </section>

              <div className="section-heading">
                <div>
                  <h3>Learning curves</h3>
                  <p>
                    {training
                      ? `${training.total_epochs} training epochs recorded`
                      : "Waiting for training history"}
                  </p>
                </div>
              </div>

              <section className="dashboard-grid">
                <article className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Training vs Validation Accuracy</h3>
                      <p>Accuracy progression across epochs</p>
                    </div>
                    <ChartNoAxesCombined size={19} />
                  </div>
                  {training?.history?.length ? (
                    <div className="chart-wrap"><AccuracyChart /></div>
                  ) : (
                    <div className="empty-inline">Training history unavailable.</div>
                  )}
                </article>

                <article className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Training vs Validation Loss</h3>
                      <p>Loss progression across epochs</p>
                    </div>
                    <Activity size={19} />
                  </div>
                  {training?.history?.length ? (
                    <div className="chart-wrap"><LossChart /></div>
                  ) : (
                    <div className="empty-inline">Loss history unavailable.</div>
                  )}
                </article>
              </section>

              <section className="panel model-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Model information</h3>
                    <p>Configuration returned by backend</p>
                  </div>
                  <Brain size={19} />
                </div>
                <div className="model-name">
                  <div className="model-avatar"><Brain size={24} /></div>
                  <div>
                    <span>ACTIVE MODEL</span>
                    <strong>{modelInfo?.model_name || "Model information unavailable"}</strong>
                  </div>
                </div>
                <div className="detail-list">
                  <div>
                    <span>Input shape</span>
                    <strong>{modelInfo?.input_shape?.join(" × ") || "—"}</strong>
                  </div>
                  <div>
                    <span>Number of classes</span>
                    <strong>{modelInfo?.num_classes ?? "—"}</strong>
                  </div>
                  <div>
                    <span>Total epochs</span>
                    <strong>{training?.total_epochs ?? "—"}</strong>
                  </div>
                  <div>
                    <span>API status</span>
                    <strong className="status-text">
                      {apiStatus === "online" ? "Connected" : "Not connected"}
                    </strong>
                  </div>
                </div>
              </section>

              <div className="footer-note">
                {lastUpdated
                  ? `Last updated: ${lastUpdated.toLocaleTimeString()}`
                  : "Waiting for backend data"}
                <span>·</span> Values are retrieved from training_history.csv.
              </div>
            </>
          )}

          {page === "results" && (
            <section className="content-section">
              <div className="page-intro">
                <div className="eyebrow">MODEL TRAINING</div>
                <h1>Training performance<span>.</span></h1>
                <p>
                  Training and validation performance across all recorded epochs.
                </p>
              </div>

              <section className="metric-grid">
                {metrics.map(({ label, value, icon: Icon, tag }) => (
                  <article className="metric-card" key={label}>
                    <div className="metric-card-top">
                      <div className="metric-icon"><Icon size={19} /></div>
                      <span className="metric-tag">{tag}</span>
                    </div>
                    <div className="metric-value">
                      {value != null ? `${Number(value).toFixed(2)}%` : "—"}
                    </div>
                    <div className="metric-label">{label}</div>
                  </article>
                ))}
              </section>

              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Accuracy history</h3>
                    <p>Training and validation accuracy by epoch</p>
                  </div>
                </div>
                {training?.history?.length ? <AccuracyChart /> :
                  <div className="empty-inline">No training history available.</div>}
              </article>

              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Loss history</h3>
                    <p>Training and validation loss by epoch</p>
                  </div>
                </div>
                {training?.history?.length ? <LossChart /> :
                  <div className="empty-inline">No loss history available.</div>}
              </article>

              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Epoch-wise training records</h3>
                    <p>All recorded training and validation values</p>
                  </div>
                </div>
                <div className="matrix-scroll">
                  <table className="matrix-table history-table">
                    <thead>
                      <tr>
                        <th>Epoch</th>
                        <th>Training Accuracy</th>
                        <th>Validation Accuracy</th>
                        <th>Training Loss</th>
                        <th>Validation Loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(training?.history || []).map(row => (
                        <tr key={row.epoch}>
                          <td>{row.epoch}</td>
                          <td>{row.training_accuracy.toFixed(2)}%</td>
                          <td>{row.validation_accuracy.toFixed(2)}%</td>
                          <td>{row.training_loss.toFixed(4)}</td>
                          <td>{row.validation_loss.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>
            </section>
          )}

          {page === "methodology" && (
            <section className="content-section">
              <div className="page-intro">
                <div className="eyebrow">RESEARCH PIPELINE</div>
                <h1>Dataset & Methodology<span>.</span></h1>
                <p>
                  The workflow used to transform EEG recordings into
                  motor imagery predictions.
                </p>
              </div>

              <article className="panel pipeline-panel">
                <div className="panel-heading">
                  <div>
                    <h3>End-to-end processing pipeline</h3>
                    <p>From EEG recordings to model evaluation</p>
                  </div>
                  <Zap size={19} />
                </div>
                <div className="pipeline-track">
                  {[
                    ["01", "EEG Data", "Raw recordings", "◉"],
                    ["02", "Preprocess", "Filter · resample", "⌁"],
                    ["03", "Model", "Feature learning", "◎"],
                    ["04", "Classify", "Four classes", "✳"],
                    ["05", "Evaluate", "Metrics & curves", "▥"]
                  ].map(([number, title, subtitle, symbol], index) => (
                    <div className="pipeline-step" key={number}>
                      <div className="pipeline-node">{symbol}</div>
                      <span className="pipeline-number">{number}</span>
                      <strong>{title}</strong>
                      <small>{subtitle}</small>
                      {index < 4 && <span className="pipeline-arrow">→</span>}
                    </div>
                  ))}
                </div>
              </article>

              <div className="method-grid">
                {[
                  ["01", "EEG Data", "Motor imagery EEG recordings from the BCI Competition IV 2a dataset."],
                  ["02", "Preprocessing", "Band-pass filtering (1–40 Hz), resampling to 128 Hz and trial preparation."],
                  ["03", "Model Input", "Preprocessed EEG trials are formatted for the deep learning model."],
                  ["04", "Classification", "The model learns patterns in EEG signals and predicts a motor imagery class."],
                  ["05", "Evaluation", "Training and validation accuracy and loss are monitored across epochs."]
                ].map(([number, title, description]) => (
                  <article className="method-card" key={number}>
                    <span className="method-number">{number}</span>
                    <div>
                      <h3>{title}</h3>
                      <p>{description}</p>
                    </div>
                  </article>
                ))}
              </div>

              <article className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Motor imagery classes</h3>
                    <p>Four classification categories</p>
                  </div>
                </div>
                <div className="class-grid">
                  {[
                    ["01", "✋", "Left hand", "Imagine moving the left hand"],
                    ["02", "🤚", "Right hand", "Imagine moving the right hand"],
                    ["03", "🙌", "Both hands", "Imagine moving both hands"],
                    ["04", "🦶", "Both feet", "Imagine moving both feet"]
                  ].map(([number, symbol, name, description]) => (
                    <div className="class-item class-visual-card" key={name}>
                      <span className="class-index">{number}</span>
                      <span className="class-emoji" aria-hidden="true">{symbol}</span>
                      <strong>{name}</strong>
                      <small>{description}</small>
                    </div>
                  ))}
                </div>
              </article>

              <div className="info-note">
                <Info size={17} />
                <p>
                  The displayed learning curves are generated from the
                  project's recorded training history.
                </p>
              </div>
            </section>
          )}

          {page === "prediction" && (
            <section className="content-section">
              <div className="page-intro">
                <div className="eyebrow">INTERACTIVE CLASSIFICATION</div>
                <h1>Prediction Demo<span>.</span></h1>
                <p>Explore the planned EEG inference workflow.</p>
              </div>

              <article className="panel upload-panel">
                <div className="upload-icon"><Upload size={27} /></div>
                <h3>EEG Sample Upload</h3>
                <p>Upload-based prediction requires an operational inference API.</p>

                <div className="upload-drop">
                  <Upload size={23} />
                  <strong>Prediction endpoint not connected yet</strong>
                  <span>
                    The current backend provides model information and
                    training history. A prediction endpoint is required
                    to enable live EEG classification here.
                  </span>
                </div>

                <div className="info-note">
                  <Info size={17} />
                  <p>This section is a placeholder. No predictions are fabricated.</p>
                </div>
              </article>
            </section>
          )}

          {page === "about" && (
            <section className="content-section">
              <div className="page-intro">
                <div className="eyebrow">ABOUT THE PROJECT</div>
                <h1>NeuroDecode-BCI<span>.</span></h1>
                <p>
                  An EEG-based motor imagery classification project
                  exploring brain-computer interface technology.
                </p>
              </div>

              <div className="about-grid">
                <article className="panel about-main">
                  <div className="about-icon"><Brain size={28} /></div>
                  <h3>Project Overview</h3>
                  <p>
                    NeuroDecode-BCI investigates the use of electroencephalography
                    (EEG) signals to recognize motor imagery patterns. The project
                    brings together EEG data preparation, deep learning, model
                    training, backend services and an interactive frontend.
                  </p>
                  <div className="about-tags">
                    <span>EEG</span>
                    <span>BCI</span>
                    <span>Deep Learning</span>
                    <span>Signal Processing</span>
                  </div>
                </article>

                <article className="panel about-main">
                  <div className="about-icon"><FileText size={28} /></div>
                  <h3>Technology Stack</h3>
                  <div className="tech-list">
                    <div><span>Frontend</span><strong>React · Vite · Recharts</strong></div>
                    <div><span>Backend</span><strong>Python · FastAPI</strong></div>
                    <div><span>ML Ecosystem</span><strong>TensorFlow · NumPy</strong></div>
                    <div><span>Data Domain</span><strong>EEG · Motor Imagery</strong></div>
                  </div>
                </article>
              </div>

              <div className="footer-note">
                Final-year B.Tech project · NeuroDecode-BCI
              </div>
            </section>
          )}

        </div>
      </main>
    </div>
  );
}

export default App;
