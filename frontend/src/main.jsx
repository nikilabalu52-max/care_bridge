import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import axios from "axios";
import {
  Activity, Bell, ChevronDown, ClipboardCheck, LayoutDashboard, LogOut,
  Search, Settings, Stethoscope, Users, CalendarDays, ArrowUpRight,
  TrendingUp, UserRound, AlertTriangle, CheckCircle2, Clock3
} from "lucide-react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend,
  Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis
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
  const [worklist, setWorklist] = useState([]);
  useEffect(() => {
    api.get("/analytics/overview").then(r => setData(r.data)).catch(() => {});
    api.get("/interventions").then(r => setWorklist(r.data.slice(0, 5))).catch(() => {});
  }, []);
  const metrics = [
    { label: "Discharged patients", value: data?.total_discharges ?? "—", icon: Users, tone: "blue", change: "Current month" },
    { label: "High-risk patients", value: data?.high_risk ?? "—", icon: AlertTriangle, tone: "red", change: "Require attention" },
    { label: "Pending reviews", value: data?.pending_reviews ?? "—", icon: ClipboardCheck, tone: "amber", change: "Clinician review" },
    { label: "Follow-up completion", value: `${data?.completion_rate ?? 0}%`, icon: CheckCircle2, tone: "teal", change: "Approved activities" },
  ];
  const trend = [
    { name: "Week 1", predicted: 18, observed: 14 },
    { name: "Week 2", predicted: 24, observed: 19 },
    { name: "Week 3", predicted: 21, observed: 17 },
    { name: "Week 4", predicted: 28, observed: 22 },
  ];
  return (
    <main className="content">
      <PageHeader eyebrow="MONDAY, NOVEMBER 27" title="Good morning, Maya" subtitle="Here is today’s clinical and operational overview." action={<button className="primary-button compact">Generate report</button>} />
      <section className="metric-grid">{metrics.map(({ label, value, icon: Icon, tone, change }) => (
        <article className="metric-card" key={label}><div className={`metric-icon ${tone}`}><Icon size={20} /></div><div><span>{label}</span><strong>{value}</strong><small>{change}</small></div></article>
      ))}</section>
      <section className="dashboard-grid">
        <article className="panel trend-panel"><div className="panel-heading"><div><span className="eyebrow">READMISSION TRENDS</span><h3>Risk & observed outcomes</h3></div><button className="text-button">Last 30 days <ChevronDown size={14} /></button></div>
          <ResponsiveContainer width="100%" height={260}><AreaChart data={trend}><defs><linearGradient id="riskFill" x1="0" y1="0" x2="0" y2="1"><stop offset="5%" stopColor="#16858f" stopOpacity={0.25}/><stop offset="95%" stopColor="#16858f" stopOpacity={0}/></linearGradient></defs><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#edf1f4"/><XAxis dataAxis dataKey="name" tick={{fill:"#7a8997",fontSize:12}} axisLine={false} tickLine={false}/><YAxis tick={{fill:"#7a8997",fontSize:12}} axisLine={false} tickLine={false}/><Tooltip/><Area type="monotone" dataKey="predicted" stroke="#16858f" strokeWidth={3} fill="url(#riskFill)" name="Predicted risk"/><Area type="monotone" dataKey="observed" stroke="#9aabbd" strokeWidth={2} fill="none" name="Observed"/></AreaChart></ResponsiveContainer>
        </article>
        <article className="panel"><div className="panel-heading"><div><span className="eyebrow">RISK DISTRIBUTION</span><h3>Active patients</h3></div></div>
          <ResponsiveContainer width="100%" height={260}><PieChart><Pie data={data?.risk_distribution || []} dataKey="value" nameKey="name" innerRadius={68} outerRadius={92} paddingAngle={3}>{(data?.risk_distribution || []).map((entry, i) => <Cell key={entry.name} fill={["#d94f59","#e6a33c","#4f86c6","#36a269"][i]} />)}</Pie><Tooltip/><Legend iconType="circle" /></PieChart></ResponsiveContainer>
        </article>
      </section>
      <article className="panel worklist-preview"><div className="panel-heading"><div><span className="eyebrow">PRIORITY WORKLIST</span><h3>Patients requiring attention</h3></div><a className="text-button" href="/worklist">View all <ArrowUpRight size={14} /></a></div>
        <div className="table-wrap"><table><thead><tr><th>Patient</th><th>Department</th><th>Risk</th><th>Recommendation</th><th>Status</th><th /></tr></thead><tbody>{worklist.map(row => <tr key={row.id}><td><div className="patient-cell"><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id}</span></div></div></td><td>{row.department}</td><td><div className="risk-score"><strong>{row.risk}%</strong><RiskBadge value={row.risk_category}/></div></td><td>{row.intervention_type}</td><td><span className={`status-pill ${row.status === "Approved" ? "approved" : ""}`}>{row.status}</span></td><td><button className="row-action">Review</button></td></tr>)}</tbody></table></div>
      </article>
    </main>
  );
}

function Patients() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  useEffect(() => { api.get("/patients", { params: { search } }).then(r => setPatients(r.data)).catch(() => {}); }, [search]);
  return <main className="content"><PageHeader eyebrow="PATIENT DIRECTORY" title="Patients" subtitle="Real encounters from the UCI Diabetes 130-US Hospitals dataset." action={<button className="primary-button compact">Add patient</button>} /><article className="panel"><div className="list-toolbar"><div className="search-box wide"><Search size={17}/><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search name or patient ID" /></div><button className="filter-button">All departments <ChevronDown size={14}/></button></div><div className="patient-grid">{patients.map(p => <article className="patient-card" key={p.id}><div className="patient-card-top"><div className="patient-avatar large">{p.name.split(" ").map(n => n[0]).join("")}</div><div><strong>{p.name}</strong><span>{p.external_id} · {p.age} yrs · {p.gender}</span></div></div><div className="patient-card-stats"><div><span>Department</span><strong>{p.department}</strong></div><div><span>Previous admissions</span><strong>{p.previous_admissions}</strong></div><div><span>Length of stay</span><strong>{p.length_of_stay} days</strong></div></div></article>)}</div></article></main>;
}

function Worklist() {
  const [rows, setRows] = useState([]);
  useEffect(() => { api.get("/interventions").then(r => setRows(r.data)).catch(() => {}); }, []);
  return <main className="content"><PageHeader eyebrow="CARE COORDINATION" title="Risk worklist" subtitle="Prioritized by model-estimated 30-day readmission risk." /><article className="panel"><div className="list-toolbar"><div className="search-box wide"><Search size={17}/><input placeholder="Search patient ID"/></div><button className="filter-button">All risk levels <ChevronDown size={14}/></button></div><div className="table-wrap"><table><thead><tr><th>Patient</th><th>Department</th><th>Risk probability</th><th>Recommended action</th><th>Priority</th><th>Status</th></tr></thead><tbody>{rows.map(row => <tr key={row.id}><td><div className="patient-cell"><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id}</span></div></div></td><td>{row.department}</td><td><strong>{row.risk}%</strong> <RiskBadge value={row.risk_category}/></td><td>{row.intervention_type}</td><td><span className={`priority ${row.priority.toLowerCase()}`}>{row.priority}</span></td><td><span className="status-pill">{row.status}</span></td></tr>)}</tbody></table></div></article></main>;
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
  return <main className="content"><PageHeader eyebrow="HUMAN-IN-THE-LOOP" title="Clinician review" subtitle="Review AI-generated recommendations before care coordination is activated." /><div className="review-layout"><article className="panel review-list"><div className="panel-heading"><h3>Awaiting review</h3><span className="count-badge">{rows.filter(r => r.status === "Pending review").length}</span></div>{rows.map(row => <button className={`review-item ${selected?.id === row.id ? "selected" : ""}`} key={row.id} onClick={() => setSelected(row)}><div className="patient-avatar">{row.patient_name.split(" ").map(n => n[0]).join("")}</div><div><strong>{row.patient_name}</strong><span>{row.patient_id} · {row.department}</span></div><strong className="review-risk">{row.risk}%</strong></button>)}</article><article className="panel review-detail">{selected ? <><span className="eyebrow">RECOMMENDED INTERVENTION</span><h2>{selected.intervention_type}</h2><div className="risk-summary"><div><span>Readmission risk</span><strong>{selected.risk}%</strong></div><RiskBadge value={selected.risk_category}/></div><p className="recommendation-reason"><strong>Why this is suggested</strong>{selected.reason}</p><div className="factor-list"><div><span>Previous admissions</span><strong>High influence</strong></div><div><span>Hospital stay</span><strong>Moderate influence</strong></div><div><span>Medication changes</span><strong>Moderate influence</strong></div></div><label className="field-label">Clinical decision<select value={decision} onChange={e => setDecision(e.target.value)}><option value="approved">Approve</option><option value="modified">Modify & approve</option><option value="escalated">Escalate</option><option value="rejected">Reject</option></select></label><label className="field-label">Clinical notes<textarea value={comments} onChange={e => setComments(e.target.value)} placeholder="Add review comments..." /></label><button className="primary-button" onClick={submitReview}>Record decision</button></> : <div className="empty-state"><ClipboardCheck size={36}/><h3>Select a recommendation</h3><p>Choose a patient to review the intervention plan.</p></div>}</article></div></main>;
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

function Analytics() {
  const [data, setData] = useState(null);
  useEffect(() => { api.get("/analytics/overview").then(r => setData(r.data)).catch(() => {}); }, []);
  const colors = { Critical: "#d94f59", High: "#e6a33c", Medium: "#4f86c6", Low: "#36a269" };
  return <main className="content"><PageHeader eyebrow="HOSPITAL PERFORMANCE" title="Analytics" subtitle="Predicted outcomes are separate from observed 30-day readmissions." /><section className="analytics-grid"><article className="panel"><div className="panel-heading"><div><span className="eyebrow">RISK DISTRIBUTION</span><h3>Current patient population</h3></div></div><ResponsiveContainer width="100%" height={320}><BarChart data={data?.risk_distribution || []} layout="vertical"><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number"/><YAxis type="category" dataKey="name" width={70}/><Tooltip/><Bar dataKey="value" radius={[0,6,6,0]}>{(data?.risk_distribution || []).map(entry => <Cell key={entry.name} fill={colors[entry.name]} />)}</Bar></BarChart></ResponsiveContainer></article><article className="panel"><div className="panel-heading"><div><span className="eyebrow">DEPARTMENT OVERVIEW</span><h3>Patient distribution</h3></div></div><ResponsiveContainer width="100%" height={320}><BarChart data={data?.department_trends || []}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="department" tick={{fontSize:11}}/><YAxis/><Tooltip/><Bar dataKey="patients" fill="#16858f" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer></article></section></main>;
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
