import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import axios from "axios";
import {
  Activity, Bell, ChevronDown, ClipboardCheck, LayoutDashboard, LogOut,
  Search, Settings, Stethoscope, Users, CalendarDays, ArrowUpRight,
  TrendingUp, AlertTriangle, CheckCircle2, Clock3, FileText, Upload,
  Download, Check
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis
} from "recharts";
import "./styles.css";

const api = axios.create({ baseURL: "/api/v1" });
api.interceptors.request.use((config) => {
  const token = localStorage.getItem("carebridge_token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

function Login() {
  const navigate = useNavigate();
  const [email, setEmail] = useState("clinician@carebridge.health");
  const [password, setPassword] = useState("demo1234");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      const { data } = await api.post("/auth/login", { email, password });
      localStorage.setItem("carebridge_token", data.access_token);
      localStorage.setItem("carebridge_user", JSON.stringify(data.user));
      navigate("/");
    } catch (err) {
      setError(err.response?.data?.detail || "Unable to sign in");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="login-page">
      <section className="login-brand">
        <div className="brand-mark"><Activity size={28} /></div>
        <div>
          <h1>CareBridge</h1>
          <p>Readmission Intelligence</p>
        </div>
        <div className="login-quote">
          <span className="quote-kicker">CLINICAL DECISION SUPPORT</span>
          <h2>Better transitions.<br />Safer recoveries.</h2>
          <p>Identify risk, coordinate care, and support informed clinical decisions.</p>
        </div>
      </section>
      <section className="login-panel">
        <form className="login-form" onSubmit={submit}>
          <span className="eyebrow">SECURE ACCESS</span>
          <h2>Welcome back</h2>
          <p>Sign in to your care coordination workspace.</p>
          {error && <div className="alert error">{error}</div>}
          <label>Email address
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
          </label>
          <label>Password
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
          </label>
          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Signing in..." : "Sign in"} <ArrowUpRight size={17} />
          </button>
          <div className="demo-hint"><strong>Demo account</strong><span>clinician@carebridge.health / demo1234</span></div>
        </form>
      </section>
    </main>
  );
}

const nav = [
  { to: "/", icon: LayoutDashboard, label: "Overview" },
  { to: "/patients", icon: Users, label: "Patients" },
  { to: "/worklist", icon: Stethoscope, label: "Risk worklist" },
  { to: "/reviews", icon: ClipboardCheck, label: "Clinician review" },
  { to: "/followups", icon: CalendarDays, label: "Follow-ups" },
  { to: "/discharge", icon: FileText, label: "Discharge instructions" },
  { to: "/analytics", icon: TrendingUp, label: "Analytics" },
];

function Shell() {
  const navigate = useNavigate();
  const user = JSON.parse(localStorage.getItem("carebridge_user") || "{}");
  function logout() {
    localStorage.removeItem("carebridge_token");
    localStorage.removeItem("carebridge_user");
    navigate("/login");
  }
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand"><div className="brand-mark small"><Activity size={20} /></div><div><strong>CareBridge</strong><span>Readmission Intelligence</span></div></div>
        <nav>
          {nav.map(({ to, icon: Icon, label }) => (
            <NavLink key={to} to={to} end={to === "/"}><Icon size={18} /><span>{label}</span></NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <button><Settings size={18} /><span>Settings</span></button>
          <button onClick={logout}><LogOut size={18} /><span>Sign out</span></button>
        </div>
      </aside>
      <div className="main-column">
        <header className="topbar">
          <div className="search-box"><Search size={17} /><input placeholder="Search patients, worklist..." /></div>
          <div className="top-actions"><button className="icon-button"><Bell size={18} /><span className="notification-dot" /></button><div className="profile"><div className="avatar">{user.name?.split(" ").map(n => n[0]).join("").slice(0, 2)}</div><div><strong>{user.name || "Care Team"}</strong><span>{user.role || "Clinician"}</span></div><ChevronDown size={15} /></div></div>
        </header>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/patients" element={<Patients />} />
          <Route path="/worklist" element={<Worklist />} />
          <Route path="/reviews" element={<Reviews />} />
          <Route path="/followups" element={<FollowUps />} />
          <Route path="/discharge" element={<DischargeInstructions />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </div>
    </div>
  );
}

function PageHeader({ eyebrow, title, subtitle, action }) {
  return <div className="page-header"><div><span className="eyebrow">{eyebrow}</span><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</div>{action}</div>;
}

function RiskBadge({ value }) {
  return <span className={`risk-badge ${value?.toLowerCase()}`}>{value}</span>;
}

function Dashboard() {
  const [data, setData] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [worklist, setWorklist] = useState([]);
  useEffect(() => {
    api.get("/analytics/overview").then(r => setData(r.data)).catch(() => {});
    api.get("/analytics/model-performance").then(r => setEvaluation(r.data)).catch(() => {});
    api.get("/interventions").then(r => setWorklist(r.data.slice(0, 5))).catch(() => {});
  }, []);
  const metrics = [
    { label: "Discharged patients", value: data?.total_discharges ?? "—", icon: Users, tone: "blue", change: "Current month" },
    { label: "High-risk patients", value: data?.high_risk ?? "—", icon: AlertTriangle, tone: "red", change: "Require attention" },
    { label: "Pending reviews", value: data?.pending_reviews ?? "—", icon: ClipboardCheck, tone: "amber", change: "Clinician review" },
    { label: "Follow-up completion", value: `${data?.completion_rate ?? 0}%`, icon: CheckCircle2, tone: "teal", change: "Approved activities" },
  ];
  return (
    <main className="content">
      <PageHeader eyebrow="CARE TEAM OVERVIEW" title="Readmission overview" subtitle="Review model estimates, observed outcomes, and follow-up priorities." />
      <section className="metric-grid">{metrics.map(({ label, value, icon: Icon, tone, change }) => (
        <article className="metric-card" key={label}><div className={`metric-icon ${tone}`}><Icon size={20} /></div><div><span>{label}</span><strong>{value}</strong><small>{change}</small></div></article>
      ))}</section>
      <section className="dashboard-grid">
        <article className="panel trend-panel"><div className="panel-heading"><div><span className="eyebrow">DEPARTMENT READMISSIONS</span><h3>Predicted vs observed rate</h3></div></div>
          <ResponsiveContainer width="100%" height={260}><BarChart data={(data?.department_trends || []).slice(0, 8)}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#edf1f4"/><XAxis dataKey="department" tick={{fill:"#7a8997",fontSize:10}} axisLine={false} tickLine={false} interval={0} angle={-15} height={48}/><YAxis unit="%" tick={{fill:"#7a8997",fontSize:11}} axisLine={false} tickLine={false}/><Tooltip formatter={(value) => `${value}%`}/><Legend/><Bar dataKey="predicted_rate" fill="#16858f" name="Mean predicted" radius={[4,4,0,0]}/><Bar dataKey="observed_rate" fill="#9aabbd" name="Observed" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer>
        </article>
        <article className="panel"><div className="panel-heading"><div><span className="eyebrow">RISK DISTRIBUTION</span><h3>Active patients</h3></div></div>
          <ResponsiveContainer width="100%" height={260}><PieChart><Pie data={data?.risk_distribution || []} dataKey="value" nameKey="name" innerRadius={68} outerRadius={92} paddingAngle={3}>{(data?.risk_distribution || []).map((entry, i) => <Cell key={entry.name} fill={["#d94f59","#e6a33c","#4f86c6","#36a269"][i]} />)}</Pie><Tooltip/><Legend iconType="circle" /></PieChart></ResponsiveContainer>
        </article>
      </section>
      <article className="panel worklist-preview"><div className="panel-heading"><div><span className="eyebrow">PRIORITY WORKLIST</span><h3>Patients requiring attention</h3></div><a className="text-button" href="/worklist">View all <ArrowUpRight size={14} /></a></div>
        <div className="table-wrap"><table><thead><tr><th>Patient</th><th>Department</th><th>Risk</th><th>Recommendation</th><th>Status</th><th /></tr></thead><tbody>{worklist.map(row => <tr key={row.id}><td><div className="patient-cell"><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id}</span></div></div></td><td>{row.department}</td><td><div className="risk-score"><strong>{row.risk}%</strong><RiskBadge value={row.risk_category}/></div></td><td>{row.intervention_type}</td><td><span className={`status-pill ${row.status === "Approved" ? "approved" : ""}`}>{row.status}</span></td><td><button className="row-action">Review</button></td></tr>)}</tbody></table></div>
      </article>
      <article className="panel model-performance"><div className="panel-heading"><div><span className="eyebrow">MODEL VALIDATION</span><h3>Patient-group holdout results</h3></div><span className="status-pill">Demo model</span></div>
        <div className="evaluation-grid">{[
          ["ROC-AUC", evaluation?.roc_auc],
          ["PR-AUC", evaluation?.pr_auc],
          ["Recall", evaluation?.recall],
          ["Balanced accuracy", evaluation?.balanced_accuracy],
        ].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value == null ? "—" : `${(value * 100).toFixed(1)}%`}</strong></div>)}</div>
        <p className="clinical-note">Evaluated on {evaluation?.test_encounters ?? "—"} held-out encounters from {evaluation?.test_patients ?? "—"} patients at a 0.50 threshold. Not clinically validated; use as demonstration only.</p>
      </article>
    </main>
  );
}

function Patients() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  const [uploadMessage, setUploadMessage] = useState(null);
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef(null);
  useEffect(() => { api.get("/patients", { params: { search } }).then(r => setPatients(r.data)).catch(() => {}); }, [search]);
  async function uploadCsv(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadMessage(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const { data } = await api.post("/patients/upload", formData);
      setUploadMessage({ type: "success", text: `Imported ${data.added} patient(s); skipped ${data.skipped} duplicate(s). Predictions and pending reviews were created.` });
      const response = await api.get("/patients", { params: { search } });
      setPatients(response.data);
    } catch (error) {
      const detail = error.response?.data?.detail;
      const text = typeof detail === "string" ? detail : detail?.errors?.join("; ") || detail?.message || "CSV upload failed.";
      setUploadMessage({ type: "error", text });
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }
  const template = "patient_id,name,age,gender,department,diagnosis,previous_admissions,previous_readmissions,medication_count,medication_changes,length_of_stay%0AP001,Example Patient,65,Female,Cardiology,Heart failure,1,0,5,1,4";
  return <main className="content">
    <PageHeader eyebrow="PATIENT DIRECTORY" title="Patients" subtitle="UCI Diabetes dataset encounters and your imported demonstration records." action={<div className="header-actions"><a className="secondary-button" href={`data:text/csv;charset=utf-8,${template}`} download="carebridge-patients-template.csv"><Download size={15}/> CSV template</a><button className="primary-button compact" onClick={() => fileInput.current?.click()} disabled={uploading}><Upload size={15}/>{uploading ? "Uploading..." : "Upload CSV"}</button><input ref={fileInput} type="file" accept=".csv,text/csv" hidden onChange={uploadCsv}/></div>} />
    <article className="panel"><div className="list-toolbar"><div className="search-box wide"><Search size={17}/><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search name or patient ID" /></div><span className="upload-hint">CSV upload validates rows, scores encounters, and queues recommendations for clinician review.</span></div>
      {uploadMessage && <div className={`upload-message ${uploadMessage.type}`}>{uploadMessage.text}</div>}
      <div className="patient-grid">{patients.map(p => <article className="patient-card" key={p.id}><div className="patient-card-top"><div className="patient-avatar large">{p.name.split(" ").map(n => n[0]).join("")}</div><div><strong>{p.name}</strong><span>{p.external_id} · {p.age} yrs · {p.gender}</span></div></div><div className="patient-card-stats"><div><span>Department</span><strong>{p.department}</strong></div><div><span>Previous admissions</span><strong>{p.previous_admissions}</strong></div><div><span>Length of stay</span><strong>{p.length_of_stay} days</strong></div></div></article>)}</div>
    </article>
  </main>;
}

function Worklist() {
  const [rows, setRows] = useState([]);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("");
  useEffect(() => { api.get("/interventions").then(r => setRows(r.data)).catch(() => {}); }, []);
  const filtered = rows.filter(row =>
    (!search || `${row.patient_id} ${row.patient_name}`.toLowerCase().includes(search.toLowerCase())) &&
    (!riskFilter || row.risk_category === riskFilter)
  );
  return <main className="content"><PageHeader eyebrow="CARE COORDINATION" title="Risk worklist" subtitle="Prioritized by model-estimated 30-day readmission risk." /><article className="panel"><div className="list-toolbar"><div className="search-box wide"><Search size={17}/><input value={search} onChange={event => setSearch(event.target.value)} placeholder="Search patient ID or name"/></div><select className="filter-select" value={riskFilter} onChange={event => setRiskFilter(event.target.value)}><option value="">All risk levels</option><option>Critical</option><option>High</option><option>Medium</option><option>Low</option></select></div><div className="table-wrap"><table><thead><tr><th>Patient</th><th>Department</th><th>Risk probability</th><th>Model drivers</th><th>Recommended action</th><th>Priority</th><th>Status</th></tr></thead><tbody>{filtered.map(row => <tr key={row.id}><td><div className="patient-cell"><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id}</span></div></div></td><td>{row.department}</td><td><strong>{row.risk}%</strong> <RiskBadge value={row.risk_category}/></td><td>{row.factors?.slice(0, 2).map(factor => <span className={`driver-chip ${factor.direction}`} key={factor.name}>{factor.name}</span>)}</td><td>{row.intervention_type}</td><td><span className={`priority ${row.priority.toLowerCase()}`}>{row.priority}</span></td><td><span className="status-pill">{row.status}</span></td></tr>)}</tbody></table>{filtered.length === 0 && <p className="empty-table">No patients match these filters.</p>}</div></article></main>;
}

function Reviews() {
  const [rows, setRows] = useState([]);
  const [selected, setSelected] = useState(null);
  const [decision, setDecision] = useState("approved");
  const [comments, setComments] = useState("");
  function load() { api.get("/interventions").then(r => setRows(r.data)).catch(() => {}); }
  useEffect(load, []);
  async function submitReview() {
    if (!selected) return;
    await api.post("/reviews", { intervention_id: selected.id, decision, comments });
    setSelected(null); setComments(""); load();
  }
  return <main className="content"><PageHeader eyebrow="HUMAN-IN-THE-LOOP" title="Clinician review" subtitle="Review AI-generated recommendations before care coordination is activated." /><div className="review-layout"><article className="panel review-list"><div className="panel-heading"><h3>Awaiting review</h3><span className="count-badge">{rows.filter(r => r.status === "Pending review").length}</span></div>{rows.map(row => <button className={`review-item ${selected?.id === row.id ? "selected" : ""}`} key={row.id} onClick={() => setSelected(row)}><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id} · {row.department}</span></div><strong className="review-risk">{row.risk}%</strong></button>)}</article><article className="panel review-detail">{selected ? <><span className="eyebrow">RECOMMENDED INTERVENTION</span><h2>{selected.intervention_type}</h2><div className="risk-summary"><div><span>Readmission risk</span><strong>{selected.risk}%</strong></div><RiskBadge value={selected.risk_category}/></div><p className="recommendation-reason"><strong>Why this is suggested</strong>{selected.reason}</p><p className="explanation-note">Model contributions show influence on the estimated risk, not causation.</p><div className="factor-list">{(selected.factors || []).map(factor => <div key={factor.name}><span>{factor.name}: {factor.value}</span><strong className={factor.direction}>{factor.direction} risk · {factor.contribution_log_odds > 0 ? "+" : ""}{factor.contribution_log_odds} log-odds</strong></div>)}</div><label className="field-label">Clinical decision<select value={decision} onChange={e => setDecision(e.target.value)}><option value="approved">Approve</option><option value="modified">Modify & approve</option><option value="escalated">Escalate</option><option value="rejected">Reject</option></select></label><label className="field-label">Clinical notes<textarea value={comments} onChange={e => setComments(e.target.value)} placeholder="Add review comments..." /></label><button className="primary-button" onClick={submitReview}>Record decision</button></> : <div className="empty-state"><ClipboardCheck size={36}/><h3>Select a recommendation</h3><p>Choose a patient to review the intervention plan.</p></div>}</article></div></main>;
}

function FollowUps() {
  const [rows, setRows] = useState([]);
  function load() { api.get("/followups").then(r => setRows(r.data)).catch(() => {}); }
  useEffect(load, []);
  async function complete(row) {
    await api.patch(`/followups/${row.id}/status`, { status: "Completed", notes: row.notes || "Follow-up completed." });
    load();
  }
  return <main className="content"><PageHeader eyebrow="POST-DISCHARGE CARE" title="Follow-up tracking" subtitle="Clinician-approved activities assigned to care coordination." /><article className="panel"><div className="followup-grid">{rows.map(row => <article className="followup-card" key={row.id}><div className="followup-card-head"><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id}</span></div><span className={`status-pill ${row.status === "Completed" ? "approved" : ""}`}>{row.status}</span></div><h3>{row.activity}</h3><div className="followup-meta"><span><CalendarDays size={14}/> {row.scheduled_date || "Not scheduled"}</span><span><Clock3 size={14}/> 30-day pathway</span></div><button className="secondary-button" onClick={() => complete(row)} disabled={row.status === "Completed"}>{row.status === "Completed" ? "Completed" : "Mark completed"}</button></article>)}</div></article></main>;
}

function DischargeInstructions() {
  const [scenarios, setScenarios] = useState([]);
  const [scenarioId, setScenarioId] = useState("");
  const [language, setLanguage] = useState("en");
  const [summary, setSummary] = useState(null);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);
  const user = JSON.parse(localStorage.getItem("carebridge_user") || "{}");
  useEffect(() => {
    api.get("/discharge/demo/scenarios").then(({ data }) => {
      setScenarios(data);
      if (data.length) setScenarioId(data[0].scenario_id);
    }).catch(error => setMessage(error.response?.data?.detail || "Unable to load synthetic demo scenarios."));
  }, []);
  useEffect(() => {
    if (!scenarioId) {
      setSummary(null);
      return;
    }
    setSummary(null);
    setMessage("");
    api.get(`/discharge/demo/scenarios/${scenarioId}`)
      .then(({ data }) => {
        setSummary(data.summary);
        if (data.summary?.content?.language) setLanguage(data.summary.content.language);
      })
      .catch(error => setMessage(error.response?.data?.detail || "Unable to load the synthetic demo draft."));
  }, [scenarioId]);
  async function generate() {
    setLoading(true);
    setMessage("");
    try {
      const { data } = await api.post(`/discharge/demo/scenarios/${scenarioId}/generate`, null, { params: { language } });
      setSummary(data);
      setMessage("Synthetic demo draft generated. Review the translation and details before approval.");
    } catch (error) {
      setMessage(error.response?.data?.detail || "Unable to generate a draft.");
    } finally {
      setLoading(false);
    }
  }
  async function approve() {
    setLoading(true);
    setMessage("");
    try {
      const { data } = await api.post(`/discharge/demo/summaries/${summary.id}/approve`, { content: summary.content });
      setSummary(data);
      setMessage("Clinician approval recorded.");
      setScenarios(current => current.map(item => item.scenario_id === data.scenario_id
        ? { ...item, summary_status: data.status } : item));
    } catch (error) {
      setMessage(error.response?.data?.detail || "Unable to approve this summary.");
    } finally {
      setLoading(false);
    }
  }
  function updateText(field, value, list = false) {
    setSummary(current => ({
      ...current,
      content: { ...current.content, [field]: list ? value.split("\n").filter(Boolean) : value },
    }));
  }
  const content = summary?.content;
  const labels = content?.labels || {};
  const editable = summary?.status === "Draft" && ["Clinician", "Administrator"].includes(user.role);
  return <main className="content">
    <PageHeader eyebrow="SYNTHETIC DEMO" title="Patient-friendly discharge instructions" subtitle="Use fictional examples for this feature only; these records do not affect the risk worklist or analytics." />
    <article className="panel discharge-panel">
      <div className="discharge-toolbar">
        <label className="field-label">Synthetic discharge example
          <select value={scenarioId} onChange={event => setScenarioId(event.target.value)}>
            {scenarios.map(item => <option value={item.scenario_id} key={item.scenario_id}>{item.patient_name} · {item.department} · {item.diagnosis}</option>)}
          </select>
        </label>
        <label className="field-label">Patient language
          <select value={language} onChange={event => setLanguage(event.target.value)}>
            <option value="en">English</option>
            <option value="ta">Tamil · தமிழ்</option>
            <option value="ml">Malayalam · മലയാളം</option>
            <option value="hi">Hindi · हिन्दी</option>
            <option value="te">Telugu · తెలుగు</option>
            <option value="kn">Kannada · ಕನ್ನಡ</option>
          </select>
        </label>
        <button className="primary-button" onClick={generate} disabled={!scenarioId || loading || !["Clinician", "Administrator"].includes(user.role)}>{loading ? "Generating..." : summary ? "Create selected-language draft" : "Generate patient draft"}</button>
        {summary && <span className={`status-pill ${summary.status === "Approved" ? "approved" : ""}`}>{summary.status}</span>}
      </div>
      {message && <div className={`upload-message ${message.includes("Unable") ? "error" : "success"}`}>{message}</div>}
      <div className="synthetic-demo-banner">{content?.synthetic_notice || "Synthetic demo data only. This is not a real patient's record or medical instructions."}</div>
      {content && <div className="discharge-content">
        <p className="discharge-intro">{content.intro}</p>
        <div className="discharge-facts">
          <div><span>{labels.patient || "Patient"}</span><strong>{content.patient} · {content.patient_id}<small>{content.department}</small></strong></div>
          <div><span>{labels.admission_reason || "Reason for stay"}</span><strong>{content.admission_reason}</strong></div>
          <div><span>{labels.discharge_date || "Discharge date"}</span><strong>{content.discharge_date}</strong></div>
        </div>
        <label className="field-label">{labels.medication_information || "Medication information"}<textarea disabled={!editable} value={content.medication_information} onChange={event => updateText("medication_information", event.target.value)}/></label>
        <label className="field-label">{labels.follow_up_arrangements || "Follow-up arrangements"}<textarea disabled={!editable} value={content.follow_up_arrangements.join("\n")} onChange={event => updateText("follow_up_arrangements", event.target.value, true)}/></label>
        <label className="field-label">{labels.care_instructions || "Care instructions"}<textarea disabled={!editable} value={content.care_instructions.join("\n")} onChange={event => updateText("care_instructions", event.target.value, true)}/></label>
        <label className="field-label">{labels.warning_signs || "Warning signs"}<textarea disabled={!editable} value={content.warning_signs.join("\n")} onChange={event => updateText("warning_signs", event.target.value, true)}/></label>
        <label className="field-label">{labels.contact_information || "Contact information"}<textarea disabled={!editable} value={content.contact_information} onChange={event => updateText("contact_information", event.target.value)}/></label>
        <p className="clinical-note">{content.review_notice}</p>
        {editable && <button className="primary-button" onClick={approve} disabled={loading}><Check size={16}/>{loading ? "Saving..." : "Approve instructions"}</button>}
      </div>}
      {!summary && !message && <div className="empty-state"><FileText size={34}/><h3>Start with a discharge draft</h3><p>Select an encounter and generate a draft using recorded information.</p></div>}
    </article>
  </main>;
}

function Analytics() {
  const [data, setData] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  useEffect(() => {
    api.get("/analytics/overview").then(r => setData(r.data)).catch(() => {});
    api.get("/analytics/model-performance").then(r => setEvaluation(r.data)).catch(() => {});
  }, []);
  const colors = { Critical: "#d94f59", High: "#e6a33c", Medium: "#4f86c6", Low: "#36a269" };
  return <main className="content">
    <PageHeader eyebrow="HOSPITAL PERFORMANCE" title="Analytics" subtitle={`Observed rate uses ${data?.observed_outcome_count ?? 0} encounters with recorded outcomes; predictions are estimates.`}/>
    <section className="analytics-grid">
      <article className="panel"><div className="panel-heading"><div><span className="eyebrow">RISK DISTRIBUTION</span><h3>Current patient population</h3></div></div><ResponsiveContainer width="100%" height={320}><BarChart data={data?.risk_distribution || []} layout="vertical"><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number"/><YAxis type="category" dataKey="name" width={70}/><Tooltip/><Bar dataKey="value" radius={[0,6,6,0]}>{(data?.risk_distribution || []).map(entry => <Cell key={entry.name} fill={colors[entry.name]} />)}</Bar></BarChart></ResponsiveContainer></article>
      <article className="panel"><div className="panel-heading"><div><span className="eyebrow">DEPARTMENT OUTCOMES</span><h3>Predicted vs observed rates</h3></div></div><ResponsiveContainer width="100%" height={320}><BarChart data={(data?.department_trends || []).slice(0, 10)}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="department" tick={{fontSize:9}} interval={0} angle={-20} height={55}/><YAxis unit="%"/><Tooltip formatter={value => `${value}%`}/><Legend/><Bar dataKey="predicted_rate" name="Mean predicted" fill="#16858f" radius={[4,4,0,0]}/><Bar dataKey="observed_rate" name="Observed" fill="#9aabbd" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></article>
    </section>
    <article className="panel model-performance"><div className="panel-heading"><div><span className="eyebrow">PATIENT-GROUP HOLDOUT</span><h3>Model evaluation</h3></div><span className="status-pill">Not clinically validated</span></div><div className="evaluation-grid">{[["ROC-AUC", evaluation?.roc_auc],["PR-AUC", evaluation?.pr_auc],["Precision", evaluation?.precision],["Recall", evaluation?.recall],["F1", evaluation?.f1],["Brier score", evaluation?.brier_score]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value == null ? "—" : value.toFixed(3)}</strong></div>)}</div><p className="clinical-note">{evaluation?.validation_method || "Loading validation details..."} · Test encounters: {evaluation?.test_encounters ?? "—"} · Threshold: {evaluation?.threshold ?? "—"}.</p></article>
  </main>;
}

function Protected() {
  return localStorage.getItem("carebridge_token") ? <Shell /> : <Navigate to="/login" />;
}

createRoot(document.getElementById("root")).render(
  <BrowserRouter>
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/*" element={<Protected />} />
    </Routes>
  </BrowserRouter>
);
