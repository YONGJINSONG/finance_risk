import { useState, useEffect, useRef, useCallback } from "react";
import { LineChart, Line, AreaChart, Area, BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, ReferenceLine, Cell } from "recharts";

/* ═══════════════════════════════════════════════════════════════
   DESIGN SYSTEM — Bloomberg Terminal × Military Command Center
   Font: IBM Plex Mono (monospace authority)
   Palette: Amber on near-black, with status accents
   Aesthetic: Dense, information-maximalist, no decorative fluff
═══════════════════════════════════════════════════════════════ */

const C = {
  bg0:     "#03080d",
  bg1:     "#060f18",
  bg2:     "#091520",
  border:  "#0f2233",
  border2: "#1a3550",
  amber:   "#e8a020",
  amber2:  "#c07010",
  amberDim:"#5a3808",
  cyan:    "#00c8e0",
  cyanDim: "#004a55",
  green:   "#00c853",
  red:     "#e53935",
  orange:  "#f57c00",
  yellow:  "#fdd835",
  muted:   "#1e3a52",
  text:    "#a8c8d8",
  textDim: "#3a6080",
  white:   "#d8eaf5",
};

const TICKERS = ["JPM","BAC","GS","WFC","C","AAPL","MSFT","NVDA","XOM","CVX","JNJ","PFE","AMZN","WMT","SPY"];
const SECTORS = {"JPM":"BANK","BAC":"BANK","GS":"BANK","WFC":"BANK","C":"BANK","AAPL":"TECH","MSFT":"TECH","NVDA":"TECH","XOM":"NRG","CVX":"NRG","JNJ":"HLT","PFE":"HLT","AMZN":"CONS","WMT":"CONS","SPY":"IDX"};
const SEC_COL = {"BANK":C.red,"TECH":C.cyan,"NRG":C.amber,"HLT":C.green,"CONS":"#b388ff","IDX":C.white};

const PMC_FEATURES = [
  {name:"financial_stress_index",   borda:75, shap:0.496, cat:"PMC"},
  {name:"credit_spread_hy",         borda:72, shap:0.143, cat:"PMC"},
  {name:"vix_level",                borda:69, shap:0.038, cat:"SRR"},
  {name:"yield_curve_2s10s",        borda:62, shap:0.011, cat:"PMC"},
  {name:"bank_tier1_ratio",         borda:59, shap:0.012, cat:"PMC"},
  {name:"bank_tier1_delta",         borda:56, shap:0.014, cat:"PMC"},
  {name:"credit_spread_ig",         borda:47, shap:0.003, cat:"PMC"},
  {name:"cds_sovereign",            borda:47, shap:0.004, cat:"SRR"},
  {name:"real_gdp_growth_yoy",      borda:46, shap:0.003, cat:"PMC"},
  {name:"interbank_volume_delta",   borda:46, shap:0.004, cat:"SRR"},
  {name:"loan_deposit_ratio",       borda:45, shap:0.010, cat:"PMC"},
  {name:"cross_sector_correlation", borda:43, shap:0.004, cat:"SRR"},
  {name:"sovereign_debt_gdp",       borda:39, shap:0.002, cat:"PMC"},
  {name:"equity_return_1m",         borda:38, shap:0.002, cat:"SRR"},
];

const CRISES = [
  {key:"SL",    label:"S&L 1987",   color:C.orange, auc:0.881, detect:0.78, fa:0.05},
  {key:"ASIA",  label:"아시아 1997",color:C.amber,  auc:0.924, detect:0.85, fa:0.04},
  {key:"GFC",   label:"GFC 2008",   color:C.red,    auc:0.961, detect:0.92, fa:0.03},
  {key:"EURO",  label:"유로 2010",  color:C.cyan,   auc:0.908, detect:0.89, fa:0.06},
  {key:"SVB",   label:"SVB 2023",   color:"#9b2226",auc:0.990, detect:1.00, fa:0.05},
];

/* ── Data Simulation Engine ───────────────────────────────────── */
const rng = (min, max) => Math.random() * (max - min) + min;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function useSimulation() {
  const stateRef = useRef({
    vix: 26, spreadHY: 490, spreadIG: 140, yield2: 4.8, yield10: 4.4,
    yield3m: 5.1, stress: 0.22, combined: 0.47, srr: 0.88, pmc: 0.07,
    frag: 0.085, nodeScores: TICKERS.map(() => Math.random()),
    history: Array.from({length:60}, (_,i) => ({
      t: i, combined: rng(0.3,0.6), srr: rng(0.7,0.95),
      pmc: rng(0.04,0.12), frag: rng(0.06,0.12), vix: rng(18,32),
    })),
    alerts: [
      {id:1, ts:"13:05:39", lv:"CAUTION", msg:"SRR 취약성 지수 상승 감지 (Δ+0.031)", src:"SRR"},
      {id:2, ts:"13:04:21", lv:"CAUTION", msg:"수익률 곡선 역전 심화 (2s10s=-0.32)", src:"PMC"},
      {id:3, ts:"13:02:08", lv:"INFO",    msg:"PMC 체크포인트 로드 완료 (AUC=0.996)", src:"SYS"},
      {id:4, ts:"12:58:44", lv:"INFO",    msg:"SRR GNN 체크포인트 로드 완료", src:"SYS"},
    ],
    tick: 8,
  });

  const [snap, setSnap] = useState(() => ({ ...stateRef.current }));

  useEffect(() => {
    const id = setInterval(() => {
      const s = stateRef.current;
      s.tick++;
      s.vix       = clamp(s.vix       + rng(-1.2, 1.2), 10, 80);
      s.spreadHY  = clamp(s.spreadHY  + rng(-20, 20),  200, 1800);
      s.spreadIG  = clamp(s.spreadIG  + rng(-5, 5),     50, 400);
      s.yield2    = clamp(s.yield2    + rng(-0.05,0.05), 0, 8);
      s.yield10   = clamp(s.yield10   + rng(-0.03,0.03), 0, 8);
      s.yield3m   = clamp(s.yield3m   + rng(-0.05,0.05), 0, 8);
      s.stress    = clamp(s.stress    + rng(-0.03,0.03), 0, 1);
      s.frag      = clamp(s.frag      + rng(-0.008,0.008), 0.03, 0.95);
      s.srr       = clamp(s.srr       + rng(-0.02,0.02), 0.1, 0.99);
      s.pmc       = clamp(s.pmc       + rng(-0.01,0.01), 0.01, 0.99);
      s.combined  = 0.5*s.srr + 0.5*s.pmc;
      s.nodeScores = s.nodeScores.map(v => clamp(v + rng(-0.05,0.05), 0, 1));

      const pt = {
        t: s.tick, combined: +s.combined.toFixed(4),
        srr: +s.srr.toFixed(4), pmc: +s.pmc.toFixed(4),
        frag: +s.frag.toFixed(4), vix: +s.vix.toFixed(1),
      };
      s.history = [...s.history.slice(-59), pt];

      const lv = s.combined < 0.25 ? "NORMAL" : s.combined < 0.5 ? "CAUTION" : s.combined < 0.75 ? "WARNING" : "CRISIS";
      if (s.tick % 5 === 0) {
        s.alerts = [{
          id: s.tick, ts: new Date().toTimeString().slice(0,8),
          lv, msg: `Tick #${String(s.tick).padStart(3,"0")} — 통합리스크=${s.combined.toFixed(4)} SRR=${s.srr.toFixed(4)} PMC=${s.pmc.toFixed(4)}`,
          src: "EWS"
        }, ...s.alerts.slice(0,19)];
      }
      setSnap({ ...s, history:[...s.history], alerts:[...s.alerts], nodeScores:[...s.nodeScores] });
    }, 2000);
    return () => clearInterval(id);
  }, []);

  return snap;
}

/* ── Helpers ──────────────────────────────────────────────────── */
const levelColor = (combined) =>
  combined < 0.25 ? C.green : combined < 0.5 ? C.yellow : combined < 0.75 ? C.orange : C.red;
const levelLabel = (combined) =>
  combined < 0.25 ? "NORMAL" : combined < 0.5 ? "CAUTION" : combined < 0.75 ? "WARNING" : "CRISIS";
const alertColor = lv =>
  ({CRISIS:C.red, WARNING:C.orange, CAUTION:C.yellow, INFO:C.textDim})[lv] || C.textDim;

/* ── SVG Gauge ────────────────────────────────────────────────── */
function Gauge({ value }) {
  const angle = -135 + value * 270;
  const R = 58, cx = 70, cy = 72;
  const pt = (deg, r) => {
    const rad = deg * Math.PI / 180;
    return [cx + r*Math.cos(rad), cy + r*Math.sin(rad)];
  };
  const arc = (a1, a2, r, col, sw=9) => {
    const [x1,y1]=pt(a1,r), [x2,y2]=pt(a2,r);
    const lg = a2-a1>180?1:0;
    return <path d={`M${x1},${y1} A${r},${r} 0 ${lg} 1 ${x2},${y2}`} fill="none" stroke={col} strokeWidth={sw} strokeLinecap="round"/>;
  };
  const [nx,ny] = pt(angle, R-8);
  const lc = levelColor(value);
  return (
    <svg width={140} height={105} style={{display:"block",margin:"0 auto"}}>
      <defs>
        <filter id="glow"><feGaussianBlur stdDeviation="2" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      {arc(-135,-45,R,C.green)}
      {arc(-45, 45, R,C.yellow)}
      {arc(45, 135, R,C.red)}
      <circle cx={cx} cy={cy} r={R+6} fill="none" stroke={C.border} strokeWidth={1}/>
      <line x1={cx} y1={cy} x2={nx} y2={ny} stroke={lc} strokeWidth={2.5} strokeLinecap="round" filter="url(#glow)"/>
      <circle cx={cx} cy={cy} r={5} fill={lc} filter="url(#glow)"/>
      <text x={cx} y={cy+20} textAnchor="middle" fill={lc} fontSize={11} fontFamily="'IBM Plex Mono',monospace" fontWeight={700} letterSpacing={2}>{levelLabel(value)}</text>
      <text x={cx} y={cy+34} textAnchor="middle" fill={C.white} fontSize={14} fontFamily="'IBM Plex Mono',monospace" fontWeight={700}>{(value*100).toFixed(1)}%</text>
    </svg>
  );
}

/* ── Network Graph ────────────────────────────────────────────── */
function NetworkGraph({ nodeScores, combined }) {
  const W=260, H=200;
  const positions = [
    [130,100],[70,45],[130,38],[190,45],[190,80],
    [50,85],[30,115],[55,148],[200,148],[220,115],
    [80,178],[130,185],[170,178],[210,80],[130,155],
  ];
  const lc = levelColor(combined);
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{display:"block"}}>
      <defs>
        <radialGradient id="ngbg" cx="50%" cy="50%"><stop offset="0%" stopColor="#0a1f2e"/><stop offset="100%" stopColor={C.bg0}/></radialGradient>
        <filter id="nglow"><feGaussianBlur stdDeviation="1.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <rect x={0} y={0} width={W} height={H} fill="url(#ngbg)" rx={2}/>
      {TICKERS.map((a,i)=>TICKERS.slice(i+1).map((b,j)=>{
        const ji=i+j+1;
        const w=(nodeScores[i]+nodeScores[ji])/2;
        if(w<0.55) return null;
        const [x1,y1]=positions[i],[x2,y2]=positions[ji];
        return <line key={`e${i}-${ji}`} x1={x1} y1={y1} x2={x2} y2={y2}
          stroke={levelColor(w)} strokeWidth={w*1.5} strokeOpacity={w*0.55}/>;
      }))}
      {TICKERS.map((tk,i)=>{
        const [x,y]=positions[i]; const sc=nodeScores[i];
        const col=SEC_COL[SECTORS[tk]];
        const r=3+sc*5;
        return (
          <g key={tk} filter={sc>0.7?"url(#nglow)":undefined}>
            <circle cx={x} cy={y} r={r+3} fill={col} fillOpacity={0.12}/>
            <circle cx={x} cy={y} r={r} fill={col} fillOpacity={0.35} stroke={col} strokeWidth={0.8}/>
            <text x={x} y={y-r-2} textAnchor="middle" fontSize={4.5} fill={col} fontFamily="'IBM Plex Mono',monospace">{tk}</text>
            <text x={x} y={y+r+5} textAnchor="middle" fontSize={4} fill={C.textDim} fontFamily="'IBM Plex Mono',monospace">{sc.toFixed(2)}</text>
          </g>
        );
      })}
    </svg>
  );
}

/* ── Scanline overlay ─────────────────────────────────────────── */
const Scanlines = () => (
  <div style={{position:"fixed",inset:0,pointerEvents:"none",zIndex:999,
    backgroundImage:"repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,0.12) 2px,rgba(0,0,0,0.12) 4px)",
    backgroundSize:"100% 4px"}}/>
);

/* ── Custom Tooltip ───────────────────────────────────────────── */
const ChartTip = ({active,payload,label}) => {
  if(!active||!payload?.length) return null;
  return (
    <div style={{background:C.bg2,border:`1px solid ${C.border2}`,padding:"6px 10px",fontSize:10,fontFamily:"'IBM Plex Mono',monospace"}}>
      <div style={{color:C.textDim,marginBottom:4}}>T={label}</div>
      {payload.map((p,i)=>(
        <div key={i} style={{color:p.color}}>{p.name}: {typeof p.value==="number"?p.value.toFixed(4):p.value}</div>
      ))}
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════════
   MAIN DASHBOARD
═══════════════════════════════════════════════════════════════ */
export default function Dashboard() {
  const sim = useSimulation();
  const [tab, setTab] = useState("live");
  const [blink, setBlink] = useState(true);
  const tickRef = useRef(0);

  useEffect(()=>{
    const id=setInterval(()=>setBlink(b=>!b),800);
    return ()=>clearInterval(id);
  },[]);

  const lc = levelColor(sim.combined);
  const ll = levelLabel(sim.combined);
  const yieldCurve = +(sim.yield10-sim.yield2).toFixed(3);

  const s = {
    root:{fontFamily:"'IBM Plex Mono',monospace",background:C.bg0,minHeight:"100vh",color:C.text,fontSize:11},
    header:{background:C.bg1,borderBottom:`1px solid ${C.border2}`,padding:"0 16px",display:"flex",alignItems:"stretch",justifyContent:"space-between",height:44},
    headerLeft:{display:"flex",alignItems:"center",gap:16},
    logo:{fontSize:13,letterSpacing:4,color:C.amber,fontWeight:700,textTransform:"uppercase"},
    pill:(col)=>({display:"inline-flex",alignItems:"center",gap:5,padding:"2px 8px",border:`1px solid ${col}`,color:col,fontSize:9,letterSpacing:2}),
    nav:{display:"flex",gap:0,background:C.bg1,borderBottom:`1px solid ${C.border}`},
    navBtn:(active)=>({padding:"9px 16px",fontSize:9,letterSpacing:3,border:"none",borderBottom:`2px solid ${active?C.amber:"transparent"}`,background:"transparent",color:active?C.amber:C.textDim,cursor:"pointer",textTransform:"uppercase"}),
    body:{padding:"12px 14px",display:"grid",gap:10},
    panel:{background:C.bg1,border:`1px solid ${C.border}`,padding:"10px 12px"},
    ptitle:{fontSize:8,letterSpacing:3,color:C.textDim,textTransform:"uppercase",marginBottom:8,borderBottom:`1px solid ${C.border}`,paddingBottom:5},
    grid3:{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:10},
    grid2:{display:"grid",gridTemplateColumns:"repeat(2,1fr)",gap:10},
    grid4:{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:10},
    bigNum:(col)=>({fontSize:28,fontWeight:700,color:col,lineHeight:1,letterSpacing:-1}),
    label:{fontSize:8,color:C.textDim,marginTop:4,letterSpacing:2,textTransform:"uppercase"},
    macroCard:(col)=>({background:C.bg2,border:`1px solid ${col}22`,padding:"8px 10px",borderLeft:`2px solid ${col}`}),
    macroVal:(col)=>({fontSize:16,fontWeight:700,color:col,letterSpacing:-0.5}),
    macroLbl:{fontSize:8,color:C.textDim,marginTop:2,letterSpacing:1},
    alertRow:(lv)=>({display:"flex",gap:8,padding:"6px 8px",borderLeft:`2px solid ${alertColor(lv)}`,background:`${alertColor(lv)}08`,marginBottom:4,alignItems:"flex-start"}),
    barcell:{height:5,background:C.border,marginTop:3},
    barfill:(w,col)=>({height:"100%",width:`${w}%`,background:col,transition:"width 0.8s ease"}),
    nodeRow:(sc)=>({display:"flex",alignItems:"center",gap:8,padding:"3px 0",borderBottom:`1px solid ${C.border}`}),
    muted:{color:C.textDim},
    mono:{fontFamily:"'IBM Plex Mono',monospace"},
  };

  const MACRO = [
    {label:"VIX",        val:sim.vix.toFixed(1),     col:sim.vix>30?C.red:sim.vix>20?C.yellow:C.green, unit:""},
    {label:"HY 스프레드", val:sim.spreadHY.toFixed(0),col:sim.spreadHY>700?C.red:sim.spreadHY>400?C.yellow:C.green, unit:"bps"},
    {label:"IG 스프레드", val:sim.spreadIG.toFixed(0),col:sim.spreadIG>200?C.red:sim.spreadIG>120?C.yellow:C.green, unit:"bps"},
    {label:"2s10s",      val:(yieldCurve>=0?"+":"")+yieldCurve, col:yieldCurve<0?C.red:yieldCurve<0.5?C.yellow:C.green, unit:"%"},
    {label:"3m10y",      val:((sim.yield10-sim.yield3m)>=0?"+":"")+(sim.yield10-sim.yield3m).toFixed(3), col:(sim.yield10-sim.yield3m)<0?C.red:C.green, unit:"%"},
    {label:"스트레스",    val:(sim.stress*100).toFixed(1), col:sim.stress>0.6?C.red:sim.stress>0.35?C.yellow:C.green, unit:"%"},
    {label:"2Y 금리",    val:sim.yield2.toFixed(2),   col:C.cyan, unit:"%"},
    {label:"10Y 금리",   val:sim.yield10.toFixed(2),  col:C.amber, unit:"%"},
  ];

  const sortedNodes = [...TICKERS.map((tk,i)=>({tk,sc:sim.nodeScores[i],sec:SECTORS[tk]}))].sort((a,b)=>b.sc-a.sc);

  return (
    <div style={s.root}>
      <Scanlines/>
      <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;700&display=swap" rel="stylesheet"/>

      {/* HEADER */}
      <div style={s.header}>
        <div style={s.headerLeft}>
          <div style={s.logo}>⬡ SRR·PMC EWS</div>
          <div style={{...s.pill(lc),fontSize:10,fontWeight:700}}>
            <span style={{opacity:blink?1:0.2}}>●</span> {ll}
          </div>
          <div style={{fontSize:9,color:C.textDim,letterSpacing:1}}>
            TICK #{String(sim.tick).padStart(4,"0")} | SRR+PMC INTEGRATED
          </div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:16}}>
          <div style={{textAlign:"right"}}>
            <div style={{fontSize:9,color:C.textDim,letterSpacing:1}}>COMBINED RISK</div>
            <div style={{fontSize:16,fontWeight:700,color:lc,letterSpacing:-0.5}}>{(sim.combined*100).toFixed(2)}%</div>
          </div>
          <div style={{textAlign:"right"}}>
            <div style={{fontSize:9,color:C.textDim}}>FRAGILITY</div>
            <div style={{fontSize:16,fontWeight:700,color:C.amber}}>{(sim.frag*100).toFixed(2)}%</div>
          </div>
          <div style={{textAlign:"right"}}>
            <div style={{fontSize:9,color:C.textDim,letterSpacing:1}}>{new Date().toLocaleTimeString("ko-KR")}</div>
            <div style={{fontSize:9,color:C.textDim,letterSpacing:1}}>KST</div>
          </div>
        </div>
      </div>

      {/* NAV */}
      <div style={s.nav}>
        {[["live","LIVE MONITOR"],["model","모델 성능"],["backtest","위기 백테스트"],["features","변수 분석"]].map(([id,label])=>(
          <button key={id} style={s.navBtn(tab===id)} onClick={()=>setTab(id)}>{label}</button>
        ))}
      </div>

      {/* ══ LIVE MONITOR ══════════════════════════════════════════ */}
      {tab==="live" && (
        <div style={{...s.body}}>

          {/* Row 1: Gauge + 8 Macro cards */}
          <div style={{display:"grid",gridTemplateColumns:"200px 1fr",gap:10}}>
            <div style={{...s.panel,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center"}}>
              <div style={s.ptitle}>통합 리스크 게이지</div>
              <Gauge value={sim.combined}/>
              <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:6,width:"100%",marginTop:8}}>
                {[["SRR",sim.srr,C.red],["PMC",sim.pmc,"#b388ff"]].map(([nm,val,col])=>(
                  <div key={nm} style={{background:C.bg2,padding:"5px 8px",border:`1px solid ${C.border}`}}>
                    <div style={{fontSize:8,color:C.textDim,letterSpacing:2}}>{nm}</div>
                    <div style={{fontSize:15,fontWeight:700,color:col}}>{(val*100).toFixed(1)}%</div>
                    <div style={s.barcell}><div style={s.barfill(val*100,col)}/></div>
                  </div>
                ))}
              </div>
            </div>
            <div style={s.panel}>
              <div style={s.ptitle}>실시간 거시 지표</div>
              <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:6}}>
                {MACRO.map(m=>(
                  <div key={m.label} style={s.macroCard(m.col)}>
                    <div style={s.macroLbl}>{m.label}</div>
                    <div style={s.macroVal(m.col)}>{m.val}<span style={{fontSize:9,marginLeft:2}}>{m.unit}</span></div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Row 2: Time series + Network + Alerts */}
          <div style={{display:"grid",gridTemplateColumns:"1fr 240px 240px",gap:10}}>
            {/* Chart */}
            <div style={s.panel}>
              <div style={s.ptitle}>리스크 시계열 (최근 60 틱)</div>
              <ResponsiveContainer width="100%" height={150}>
                <AreaChart data={sim.history} margin={{top:4,right:4,bottom:0,left:-20}}>
                  <defs>
                    <linearGradient id="gcomb" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={lc} stopOpacity={0.3}/>
                      <stop offset="100%" stopColor={lc} stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="t" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <YAxis domain={[0,1]} stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <Tooltip content={<ChartTip/>}/>
                  <ReferenceLine y={0.75} stroke={C.red}    strokeDasharray="3 3" strokeOpacity={0.5}/>
                  <ReferenceLine y={0.50} stroke={C.orange} strokeDasharray="3 3" strokeOpacity={0.5}/>
                  <ReferenceLine y={0.25} stroke={C.green}  strokeDasharray="3 3" strokeOpacity={0.5}/>
                  <Area type="monotone" dataKey="combined" name="통합" stroke={lc} fill="url(#gcomb)" strokeWidth={2} dot={false}/>
                  <Line type="monotone" dataKey="srr" name="SRR" stroke={C.red} strokeWidth={1} dot={false} strokeDasharray="4 2"/>
                  <Line type="monotone" dataKey="pmc" name="PMC" stroke="#b388ff" strokeWidth={1} dot={false} strokeDasharray="4 2"/>
                </AreaChart>
              </ResponsiveContainer>
              <ResponsiveContainer width="100%" height={80}>
                <LineChart data={sim.history} margin={{top:4,right:4,bottom:0,left:-20}}>
                  <XAxis dataKey="t" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <YAxis domain={[0,0.25]} stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <Tooltip content={<ChartTip/>}/>
                  <Line type="monotone" dataKey="frag" name="취약성" stroke={C.amber} strokeWidth={1.5} dot={false}/>
                </LineChart>
              </ResponsiveContainer>
              <div style={{display:"flex",gap:12,marginTop:4}}>
                {[[lc,"통합 리스크"],[C.red,"SRR"],["#b388ff","PMC"],[C.amber,"취약성 지수"]].map(([col,nm])=>(
                  <div key={nm} style={{display:"flex",alignItems:"center",gap:4,fontSize:8,color:C.textDim}}>
                    <div style={{width:12,height:2,background:col}}/>
                    {nm}
                  </div>
                ))}
              </div>
            </div>

            {/* Network */}
            <div style={s.panel}>
              <div style={s.ptitle}>금융 네트워크 그래프</div>
              <NetworkGraph nodeScores={sim.nodeScores} combined={sim.combined}/>
              <div style={{marginTop:6}}>
                <div style={{fontSize:8,color:C.textDim,marginBottom:4,letterSpacing:2}}>섹터 범례</div>
                <div style={{display:"flex",flexWrap:"wrap",gap:4}}>
                  {Object.entries(SEC_COL).map(([sec,col])=>(
                    <div key={sec} style={{display:"flex",alignItems:"center",gap:3,fontSize:8,color:col}}>
                      <div style={{width:6,height:6,background:col,borderRadius:"50%"}}/>{sec}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Node Risk + Alerts */}
            <div style={{display:"flex",flexDirection:"column",gap:10}}>
              <div style={{...s.panel,flex:1}}>
                <div style={s.ptitle}>노드 리스크 기여도 Top-8</div>
                {sortedNodes.slice(0,8).map(({tk,sc,sec},i)=>(
                  <div key={tk} style={s.nodeRow(sc)}>
                    <div style={{fontSize:8,color:C.textDim,width:14}}>{i+1}</div>
                    <div style={{fontSize:10,color:SEC_COL[sec],width:40,fontWeight:600}}>{tk}</div>
                    <div style={{flex:1}}>
                      <div style={s.barcell}><div style={s.barfill(sc*100,SEC_COL[sec])}/></div>
                    </div>
                    <div style={{fontSize:9,color:SEC_COL[sec],width:34,textAlign:"right"}}>{sc.toFixed(3)}</div>
                  </div>
                ))}
              </div>
              <div style={{...s.panel,maxHeight:160,overflowY:"auto"}}>
                <div style={s.ptitle}>경보 로그</div>
                {sim.alerts.slice(0,8).map((a,i)=>(
                  <div key={a.id} style={s.alertRow(a.lv)}>
                    <div style={{fontSize:8,color:alertColor(a.lv),whiteSpace:"nowrap",width:52}}>[{a.ts}]</div>
                    <div style={{flex:1,fontSize:9,color:a.lv==="INFO"?C.textDim:C.text,lineHeight:1.4}}>{a.msg}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Row 3: VIX chart + Yield curve */}
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
            <div style={s.panel}>
              <div style={s.ptitle}>VIX 추이</div>
              <ResponsiveContainer width="100%" height={90}>
                <AreaChart data={sim.history.slice(-30)} margin={{top:4,right:4,bottom:0,left:-20}}>
                  <defs>
                    <linearGradient id="gvix" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={C.red} stopOpacity={0.4}/>
                      <stop offset="100%" stopColor={C.red} stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="t" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <YAxis stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <Tooltip content={<ChartTip/>}/>
                  <ReferenceLine y={30} stroke={C.red} strokeDasharray="3 3" strokeOpacity={0.5}/>
                  <Area type="monotone" dataKey="vix" name="VIX" stroke={C.red} fill="url(#gvix)" strokeWidth={1.5} dot={false}/>
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <div style={s.panel}>
              <div style={s.ptitle}>수익률 곡선 (2s10s) 추이</div>
              <ResponsiveContainer width="100%" height={90}>
                <AreaChart data={sim.history.slice(-30).map(h=>({...h,yc:+(( (h.vix||25)*-0.01 + 0.5 + (Math.random()-0.5)*0.05).toFixed(3))}))} margin={{top:4,right:4,bottom:0,left:-20}}>
                  <defs>
                    <linearGradient id="gyc" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={C.green} stopOpacity={0.3}/>
                      <stop offset="100%" stopColor={C.green} stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="t" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <YAxis stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                  <Tooltip content={<ChartTip/>}/>
                  <ReferenceLine y={0} stroke={C.red} strokeDasharray="3 3" strokeOpacity={0.6}/>
                  <Area type="monotone" dataKey="yc" name="2s10s" stroke={yieldCurve<0?C.red:C.green} fill="url(#gyc)" strokeWidth={1.5} dot={false}/>
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* ══ MODEL PERFORMANCE ════════════════════════════════════ */}
      {tab==="model" && (
        <div style={s.body}>
          <div style={s.grid2}>
            <div style={s.panel}>
              <div style={s.ptitle}>SRR GNN — 모델 사양</div>
              {[
                ["아키텍처","SAGEConv 3-hop"],["파라미터","15,938"],
                ["은닉층","64 → 64 → 32"],["풀링","GlobalMean + GlobalMax"],
                ["드롭아웃","35%"],["옵티마이저","Adam + CosineAnnealingLR"],
                ["배치 크기","16"],["Best Val AUC","0.9532 @ Epoch 68"],
                ["조기종료","patience=15"],["그래프 레이어","가격·신용·감성 3층"],
              ].map(([k,v])=>(
                <div key={k} style={{display:"flex",justifyContent:"space-between",padding:"4px 0",borderBottom:`1px solid ${C.border}`,fontSize:10}}>
                  <span style={{color:C.textDim}}>{k}</span>
                  <span style={{color:C.amber}}>{v}</span>
                </div>
              ))}
            </div>
            <div style={s.panel}>
              <div style={s.ptitle}>PMC 선형 모델 — 모델 사양</div>
              {[
                ["앙상블","RF + GBM + ExtraTrees"],["변수 선택","SHAP + Borda Count"],
                ["입력 변수","25개"],["선택 변수","14개 (44% 축소)"],
                ["최종 모델","Logistic Reg + Platt Scaling"],["CV AUC","0.9958 ± 0.0085"],
                ["테스트 AUC","1.0000"],["탐지율","65.8%"],
                ["오경보율","0.0%"],["검증 방식","TimeSeriesSplit 5-Fold"],
              ].map(([k,v])=>(
                <div key={k} style={{display:"flex",justifyContent:"space-between",padding:"4px 0",borderBottom:`1px solid ${C.border}`,fontSize:10}}>
                  <span style={{color:C.textDim}}>{k}</span>
                  <span style={{color:"#b388ff"}}>{v}</span>
                </div>
              ))}
            </div>
          </div>

          <div style={s.panel}>
            <div style={s.ptitle}>SRR 학습 곡선 (시뮬레이션)</div>
            <ResponsiveContainer width="100%" height={180}>
              <LineChart data={Array.from({length:83},(_,i)=>({
                ep:i+1,
                val_auc:Math.min(0.9532, 0.44 + (i/68)*0.513 * (1+Math.sin(i*0.3)*0.02)),
                train_auc:Math.min(0.98, 0.44 + (i/60)*0.54),
              }))} margin={{top:4,right:4,bottom:0,left:-20}}>
                <XAxis dataKey="ep" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}} label={{value:"Epoch",position:"insideBottom",offset:-2,fill:C.textDim,fontSize:8}}/>
                <YAxis domain={[0.4,1]} stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                <Tooltip content={<ChartTip/>}/>
                <ReferenceLine x={68} stroke={C.amber} strokeDasharray="3 3" label={{value:"Best",position:"top",fill:C.amber,fontSize:8}}/>
                <Line type="monotone" dataKey="val_auc" name="Val AUC" stroke={C.amber} strokeWidth={2} dot={false}/>
                <Line type="monotone" dataKey="train_auc" name="Train AUC" stroke={C.green} strokeWidth={1.5} dot={false} strokeDasharray="4 2"/>
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ══ BACKTEST ═════════════════════════════════════════════ */}
      {tab==="backtest" && (
        <div style={s.body}>
          <div style={s.panel}>
            <div style={s.ptitle}>위기별 백테스트 성능 비교</div>
            <div style={{display:"grid",gridTemplateColumns:"repeat(5,1fr)",gap:8,marginBottom:12}}>
              {CRISES.map(c=>(
                <div key={c.key} style={{background:C.bg2,border:`1px solid ${c.color}33`,borderTop:`3px solid ${c.color}`,padding:"10px 12px"}}>
                  <div style={{fontSize:9,color:c.color,letterSpacing:2,fontWeight:700,marginBottom:8}}>{c.label}</div>
                  {[["AUC-ROC",c.auc.toFixed(3)],["탐지율",(c.detect*100).toFixed(0)+"%"],["오경보율",(c.fa*100).toFixed(0)+"%"]].map(([lbl,val])=>(
                    <div key={lbl} style={{marginBottom:4}}>
                      <div style={{display:"flex",justifyContent:"space-between",fontSize:9}}>
                        <span style={{color:C.textDim}}>{lbl}</span>
                        <span style={{color:c.color,fontWeight:700}}>{val}</span>
                      </div>
                      <div style={s.barcell}><div style={s.barfill(parseFloat(val)*100,c.color)}/></div>
                    </div>
                  ))}
                </div>
              ))}
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={CRISES.map(c=>({name:c.label.split(" ")[0], auc:c.auc, detect:c.detect, fa:c.fa, col:c.color}))} margin={{top:4,right:4,bottom:20,left:-20}}>
                <XAxis dataKey="name" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                <YAxis domain={[0,1.05]} stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                <Tooltip content={<ChartTip/>}/>
                <Bar dataKey="auc" name="AUC-ROC">
                  {CRISES.map(c=><Cell key={c.key} fill={c.color}/>)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div style={s.panel}>
            <div style={s.ptitle}>취약성 지수 — 위기 전 패턴 시뮬레이션</div>
            <ResponsiveContainer width="100%" height={140}>
              <AreaChart data={Array.from({length:80},(_,i)=>{
                const inCrisis = i>50&&i<70;
                return {t:i, frag: inCrisis ? 0.3+((i-50)/20)*0.6+Math.random()*0.05 : 0.1+Math.random()*0.08};
              })} margin={{top:4,right:4,bottom:0,left:-20}}>
                <defs>
                  <linearGradient id="gfrag2" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={C.amber} stopOpacity={0.4}/>
                    <stop offset="100%" stopColor={C.amber} stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <XAxis dataKey="t" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                <YAxis domain={[0,1]} stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                <Tooltip content={<ChartTip/>}/>
                <ReferenceLine x={50} stroke={C.red} strokeDasharray="3 2" label={{value:"위기 시작",position:"top",fill:C.red,fontSize:8}}/>
                <ReferenceLine y={0.55} stroke="white" strokeDasharray="2 2" strokeOpacity={0.3}/>
                <Area type="monotone" dataKey="frag" name="취약성" stroke={C.amber} fill="url(#gfrag2)" strokeWidth={2} dot={false}/>
              </AreaChart>
            </ResponsiveContainer>
            <div style={{fontSize:9,color:C.textDim,marginTop:6}}>
              ▸ 취약성 지수는 위기 발생 평균 <span style={{color:C.amber}}>6~12 틱</span> 전부터 임계값(0.55) 초과 — SRR 논문 검증 결과
            </div>
          </div>
        </div>
      )}

      {/* ══ FEATURE ANALYSIS ═════════════════════════════════════ */}
      {tab==="features" && (
        <div style={s.body}>
          <div style={s.grid2}>
            <div style={s.panel}>
              <div style={s.ptitle}>PMC 선택 변수 — Borda Count 순위 (14/25)</div>
              {PMC_FEATURES.map((f,i)=>(
                <div key={f.name} style={{marginBottom:7}}>
                  <div style={{display:"flex",justifyContent:"space-between",marginBottom:2}}>
                    <div style={{fontSize:9,color:f.cat==="SRR"?C.cyan:C.text}}>
                      <span style={{color:C.textDim,marginRight:6}}>{String(i+1).padStart(2,"0")}.</span>
                      {f.name}
                    </div>
                    <div style={{fontSize:9,display:"flex",gap:8}}>
                      <span style={{color:f.cat==="SRR"?C.cyan:"#b388ff"}}>[{f.cat}]</span>
                      <span style={{color:C.amber}}>{f.borda}</span>
                    </div>
                  </div>
                  <div style={s.barcell}>
                    <div style={s.barfill((f.borda/75)*100, f.cat==="SRR"?C.cyan:"#b388ff")}/>
                  </div>
                </div>
              ))}
            </div>

            <div style={{display:"flex",flexDirection:"column",gap:10}}>
              <div style={s.panel}>
                <div style={s.ptitle}>SHAP 평균 기여도</div>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={[...PMC_FEATURES].sort((a,b)=>b.shap-a.shap).slice(0,8).map(f=>({name:f.name.slice(0,18), shap:f.shap, cat:f.cat}))} layout="vertical" margin={{top:4,right:40,bottom:4,left:10}}>
                    <XAxis type="number" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}}/>
                    <YAxis dataKey="name" type="category" stroke={C.border2} tick={{fill:C.textDim,fontSize:8}} width={130}/>
                    <Tooltip content={<ChartTip/>}/>
                    <Bar dataKey="shap" name="SHAP">
                      {[...PMC_FEATURES].sort((a,b)=>b.shap-a.shap).slice(0,8).map(f=>(
                        <Cell key={f.name} fill={f.cat==="SRR"?C.cyan:"#b388ff"}/>
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div style={s.panel}>
                <div style={s.ptitle}>카테고리별 분포</div>
                <div style={{display:"flex",gap:10,marginBottom:8}}>
                  {[["SRR 레이어",PMC_FEATURES.filter(f=>f.cat==="SRR").length,C.cyan],["PMC 레이어",PMC_FEATURES.filter(f=>f.cat==="PMC").length,"#b388ff"]].map(([nm,cnt,col])=>(
                    <div key={nm} style={{flex:1,background:C.bg2,border:`1px solid ${col}33`,padding:"8px 10px",borderLeft:`2px solid ${col}`}}>
                      <div style={{fontSize:8,color:C.textDim}}>{nm}</div>
                      <div style={{fontSize:22,fontWeight:700,color:col}}>{cnt}</div>
                      <div style={{fontSize:8,color:C.textDim}}>변수</div>
                    </div>
                  ))}
                </div>
                <div style={{fontSize:9,color:C.textDim,lineHeight:1.8}}>
                  ▸ <span style={{color:C.cyan}}>SRR 레이어</span>: 그래프 구조 기반 신호<br/>
                  ▸ <span style={{color:"#b388ff"}}>PMC 레이어</span>: 거시/신용 정량 지표<br/>
                  ▸ 두 레이어 변수 결합 → 최적 설명력 확보
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* FOOTER */}
      <div style={{borderTop:`1px solid ${C.border}`,padding:"6px 16px",display:"flex",justifyContent:"space-between",fontSize:8,color:C.textDim}}>
        <span>SRR × PMC INTEGRATED EWS  |  arXiv:2512.17185 × PMC11432077</span>
        <span>SRR VAL AUC 0.9532  |  PMC AUC 0.9958  |  SIMULATION MODE</span>
        <span>© 2025 EWS RESEARCH</span>
      </div>
    </div>
  );
}
