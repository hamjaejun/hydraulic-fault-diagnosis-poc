package HydCycle "ZeMA-like full 60 s work cycle: pump (+internal leak) -> accumulator node (PS1) -> V10 (with switching lag) -> node 2 (PS2) -> load valve V11 (pressure schedule); relief at node 1"
  import SI = Modelica.Units.SI;

  model Node "pressure node: oil compressibility (+ optional polytropic accumulator)"
    extends OpenHydraulics.Interfaces.NPort;
    parameter SI.Volume V_line = 0.14e-3 annotation(Evaluate = false);
    parameter SI.BulkModulus B_oil = 1.5e9 annotation(Evaluate = false);
    parameter Boolean hasAcc = true;
    parameter SI.Volume V0 = 0.77e-3 annotation(Evaluate = false);
    parameter SI.AbsolutePressure p0 = 131e5 annotation(Evaluate = false);
    parameter Real n = 1.515 annotation(Evaluate = false);
    parameter SI.AbsolutePressure p_start = 152.5e5 annotation(Evaluate = false);
    SI.AbsolutePressure P(start = p_start, fixed = true);
    Real C;
  equation
    C = V_line / B_oil + (if hasAcc and P > p0 then V0 / (n * P) * (p0 / P) ^ (1 / n) else 0);
    oil.density(P) * C * der(P) = sum(port.m_flow);
    for i in 1:n_ports loop
      p[i] = P;
    end for;
    annotation(Icon(graphics = {Ellipse(extent = {{-20, 20}, {20, -20}}, lineColor = {0, 0, 0}, fillColor = {0, 0, 0}, fillPattern = FillPattern.Solid), Text(extent = {{-100, 60}, {100, 25}}, textString = "%name")}));
  end Node;

  model RealAccNode "pressure node with a 'realistic' diaphragm accumulator (truth model, NOT what the estimator assumes):
    real gas Z = 1 + b p, gas energy balance with wall heat transfer (time constant tau_th), diaphragm stretch pressure,
    oil always present (node pressure stays above precharge in this cycle)"
    extends OpenHydraulics.Interfaces.NPort;
    parameter SI.Volume V_line = 0.14e-3 annotation(Evaluate = false);
    parameter SI.BulkModulus B_oil = 1.5e9 annotation(Evaluate = false);
    parameter SI.Volume V0 = 0.6e-3 "gas volume at precharge" annotation(Evaluate = false);
    parameter SI.AbsolutePressure p0 = 131e5 "precharge at wall temperature" annotation(Evaluate = false);
    parameter SI.Temperature Tw = 309.15 "wall/oil temperature" annotation(Evaluate = false);
    parameter Real b = 3.5e-9 "real-gas coefficient Z = 1 + b p [1/Pa] (N2 ~ 0.07 at 200 bar)" annotation(Evaluate = false);
    parameter Real tau_th = 3 "thermal time constant of the gas [s]" annotation(Evaluate = false);
    parameter SI.Pressure k_d = 10e5 "diaphragm stretch pressure at V_oil = V0" annotation(Evaluate = false);
    parameter Real gamma = 1.4;
    parameter SI.AbsolutePressure p_start = 152.5e5 annotation(Evaluate = false);
    parameter Real mR = p0 * V0 / ((1 + b * p0) * Tw) "gas amount x R [J/K]";
    SI.AbsolutePressure P "oil-side pressure";
    SI.AbsolutePressure pg "gas pressure";
    SI.Volume Voil(start = 0.1e-3) "oil in accumulator";
    SI.Temperature Tg(start = Tw) "gas temperature";
    SI.Volume Vg = V0 - Voil;
  initial equation
    P = p_start;
    Tg = Tw;
  equation
    pg = mR * Tg / (Vg - mR * Tg * b);
    P = pg + k_d * (Voil / V0) ^ 2;
    der(Tg) = (gamma - 1) * pg / mR * der(Voil) + (Tw - Tg) / tau_th;
    oil.density(P) * (V_line / B_oil * der(P) + der(Voil)) = sum(port.m_flow);
    for i in 1:n_ports loop
      p[i] = P;
    end for;
    annotation(Icon(coordinateSystem(extent = {{-100, -100}, {100, 100}}), graphics = {Rectangle(extent = {{-40, 90}, {40, -60}}, radius = 30, lineColor = {0, 0, 0}, fillColor = {230, 240, 255}, fillPattern = FillPattern.Solid, lineThickness = 0.5), Line(points = {{-40, 20}, {40, 20}}, color = {0, 0, 255}, thickness = 1), Text(extent = {{-36, 80}, {36, 30}}, textString = "N2"), Line(points = {{0, -60}, {0, -100}}, thickness = 0.5), Text(extent = {{-100, -100}, {100, -140}}, textString = "%name")}));
  end RealAccNode;

  model DiaAccNode "diaphragm accumulator with (1) elastic diaphragm around a neutral position vn (fraction of V0):
    oil pressure = gas pressure + k_d (Voil/V0 - vn); below vn the stretched diaphragm pulls oil in (P < pg),
    (2) shell contact when the accumulator empties (Voil -> 0, smooth exponential stop), (3) real gas + gas energy balance"
    extends OpenHydraulics.Interfaces.NPort;
    parameter SI.Volume V_line = 0.14e-3 annotation(Evaluate = false);
    parameter SI.BulkModulus B_oil = 1.5e9 annotation(Evaluate = false);
    parameter SI.Volume V0 = 0.6e-3 annotation(Evaluate = false);
    parameter SI.AbsolutePressure p0 = 131e5 "gas precharge at wall temperature" annotation(Evaluate = false);
    parameter SI.Temperature Tw = 309.15 annotation(Evaluate = false);
    parameter Real b = 3.5e-9 annotation(Evaluate = false);
    parameter Real tau_th = 3 annotation(Evaluate = false);
    parameter SI.Pressure k_d = 0 "diaphragm stiffness [Pa per unit Voil/V0]" annotation(Evaluate = false);
    parameter Real vn = 0 "neutral diaphragm position as oil fraction of V0" annotation(Evaluate = false);
    parameter SI.Pressure k_c = 1e5 "shell contact stiffness scale" annotation(Evaluate = false);
    parameter Real eps_c = 1e-3 "contact length scale as fraction of V0" annotation(Evaluate = false);
    parameter Real gamma = 1.4;
    parameter SI.AbsolutePressure p_start = 152.5e5 annotation(Evaluate = false);
    parameter Real mR = p0 * V0 / ((1 + b * p0) * Tw);
    SI.AbsolutePressure P;
    SI.AbsolutePressure pg;
    SI.Volume Voil(start = 0.05e-3);
    SI.Temperature Tg(start = Tw);
    SI.Volume Vg = V0 - Voil;
  initial equation
    P = p_start;
    Tg = Tw;
  equation
    pg = mR * Tg / (Vg - mR * Tg * b);
    P = pg + k_d * (Voil / V0 - vn) - k_c * (exp(-Voil / (eps_c * V0)) - 1);
    der(Tg) = (gamma - 1) * pg / mR * der(Voil) + (Tw - Tg) / tau_th;
    oil.density(P) * (V_line / B_oil * der(P) + der(Voil)) = sum(port.m_flow);
    for i in 1:n_ports loop
      p[i] = P;
    end for;
  end DiaAccNode;

  model CycleDia "CycleReal with the diaphragm/contact accumulator DiaAccNode"
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    parameter Real Q_lpm = 7.49 annotation(Evaluate = false);
    parameter Real V0_L = 0.6 annotation(Evaluate = false);
    parameter Real V_line_L = 0.14 annotation(Evaluate = false);
    parameter Real V2_L = 0.2 annotation(Evaluate = false);
    parameter Real dpV10_nom_bar = 26 annotation(Evaluate = false);
    parameter Real dpV10_c_bar = 23.8 annotation(Evaluate = false);
    parameter Real load_tau = 0.08 annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 annotation(Evaluate = false);
    parameter Real p0_bar = 130 "gas precharge at oil temperature [bar gauge]" annotation(Evaluate = false);
    parameter Real T_oil_C = 36 annotation(Evaluate = false);
    parameter Real b_gas = 3.5e-9 annotation(Evaluate = false);
    parameter Real tau_th = 3 annotation(Evaluate = false);
    parameter Real k_d_bar = 0 annotation(Evaluate = false);
    parameter Real vn = 0 annotation(Evaluate = false);
    parameter Real p_start_bar = 151.5 annotation(Evaluate = false);
    parameter Real t_cmd = 9.32 annotation(Evaluate = false);
    parameter Real L1 = 117.4 annotation(Evaluate = false);
    parameter Real L2 = 127.4 annotation(Evaluate = false);
    parameter Real L3 = 137.3 annotation(Evaluate = false);
    parameter Real L4 = 127.4 annotation(Evaluate = false);
    parameter Real L5 = 122.3 annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm);
    DiaAccNode node1(n_ports = 3, V_line = V_line_L * 1e-3, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_oil_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    Node node2(n_ports = 2, hasAcc = false, V_line = V2_L * 1e-3, p_start = 1e5);
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);
    Orifice2 v10(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5);
    LoadValve v11(Kl = 3 * Q_lpm / 60000 / 120e5, tau = load_tau);
    OpenHydraulics.Basic.OpenTank tank1(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank3(p_const = 1e5);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p2_bar = node2.P / 1e5 - 1 "PS2";
    Real fs1_lpm = v10.q * 60000 "FS1";
    Real voil_mL = node1.Voil * 1e6;
  equation
    v10.x = if time < t_cmd then 0 else min(1, (time - t_cmd) / 0.05);
    v11.p_set = 1e5 * (if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 else if time < 39 then L3 else if time < 49 then L4 else L5);
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(relief.port_b, tank1.port);
    connect(v10.port_a, node1.port[3]);
    connect(v10.port_b, node2.port[1]);
    connect(v11.port_a, node2.port[2]);
    connect(v11.port_b, tank3.port);
  end CycleDia;

  model CycleGen "circuit generator v1 model: ZeMA-type topology, every spec / fault / uncertain parameter exposed.
    accumulator = DiaAccNode (real gas, gas energy balance, diaphragm, shell contact); gas wall temperature T_wall_C is
    separate from oil temperature (warm-up lag); pump leak = turbulent orifice (fault) + laminar base leak (healthy wear);
    V10 = dead time + opening time; V11 = 5-step load schedule"
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    parameter Real Q_lpm = 7.5 annotation(Evaluate = false);
    parameter Real V0_L = 0.6 annotation(Evaluate = false);
    parameter Real V_line_L = 0.14 annotation(Evaluate = false);
    parameter Real V2_L = 0.2 annotation(Evaluate = false);
    parameter Real B_oil = 1.5e9 annotation(Evaluate = false);
    parameter Real dpV10_nom_bar = 26 annotation(Evaluate = false);
    parameter Real dpV10_c_bar = 23.8 annotation(Evaluate = false);
    parameter Real load_tau = 0.08 annotation(Evaluate = false);
    parameter Real load_gain = 3 "load valve capacity relative to pump flow at 120 bar" annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 annotation(Evaluate = false);
    parameter Real p0_bar = 130 "gas precharge at wall temperature [bar gauge]" annotation(Evaluate = false);
    parameter Real T_wall_C = 36 annotation(Evaluate = false);
    parameter Real b_gas = 3.5e-9 annotation(Evaluate = false);
    parameter Real tau_th = 3 annotation(Evaluate = false);
    parameter Real k_d_bar = 0 annotation(Evaluate = false);
    parameter Real vn = 0 annotation(Evaluate = false);
    parameter Real leak_d_mm = 0 annotation(Evaluate = false);
    parameter Real G_base = 0 "laminar base leak conductance [m3/s/Pa]" annotation(Evaluate = false);
    parameter Real valve_lag = 0 annotation(Evaluate = false);
    parameter Real valve_tau = 0.035 annotation(Evaluate = false);
    parameter Real p_start_bar = 148 annotation(Evaluate = false);
    parameter Real t_close = 0 "v1.1: V10 still open from the previous cycle until t_close [s] (0 = start closed, v1)" annotation(Evaluate = false);
    parameter Real p2_start_bar = 0 "v1.1: PS2 at t = 0 (previous cycle's last load step)" annotation(Evaluate = false);
    parameter Real t_cmd = 9.32 annotation(Evaluate = false);
    parameter Real L1 = 117.4 annotation(Evaluate = false);
    parameter Real L2 = 127.4 annotation(Evaluate = false);
    parameter Real L3 = 137.3 annotation(Evaluate = false);
    parameter Real L4 = 127.4 annotation(Evaluate = false);
    parameter Real L5 = 122.3 annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm);
    DiaAccNode node1(n_ports = 5, V_line = V_line_L * 1e-3, B_oil = B_oil, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    Node node2(n_ports = 2, hasAcc = false, V_line = V2_L * 1e-3, B_oil = B_oil, p_start = (p2_start_bar + 1) * 1e5);
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);
    Orifice2 leakO(K = 0.6 * 3.14159265 / 4 * (leak_d_mm * 1e-3) ^ 2 * sqrt(2 / 870), dp_c = 0);
    LaminarLeak leakB(G = G_base);
    Orifice2 v10(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5);
    LoadValve v11(Kl = load_gain * Q_lpm / 60000 / 120e5, tau = load_tau);
    OpenHydraulics.Basic.OpenTank tank1(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank2(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank3(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank4(p_const = 1e5);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p2_bar = node2.P / 1e5 - 1 "PS2";
    Real fs1_lpm = v10.q * 60000 "FS1";
  equation
    leakO.x = 1;
    v10.x = if time < t_close then 1 - time / max(t_close, 1e-6) else if time < t_cmd + valve_lag then 0 else min(1, (time - t_cmd - valve_lag) / valve_tau);
    v11.p_set = 1e5 * (if time < t_close then L5 else if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 else if time < 39 then L3 else if time < 49 then L4 else L5);
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(relief.port_b, tank1.port);
    connect(leakO.port_a, node1.port[3]);
    connect(leakO.port_b, tank2.port);
    connect(leakB.port_a, node1.port[4]);
    connect(leakB.port_b, tank4.port);
    connect(v10.port_a, node1.port[5]);
    connect(v10.port_b, node2.port[1]);
    connect(v11.port_a, node2.port[2]);
    connect(v11.port_b, tank3.port);
  end CycleGen;

  partial model GenBase "common parameters / components of the v2 topologies (pump node 1 with accumulator A, main valve V10, main load V11)"
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    parameter Real Q_lpm = 7.5 annotation(Evaluate = false);
    parameter Real V0_L = 0.6 annotation(Evaluate = false);
    parameter Real V_line_L = 0.14 annotation(Evaluate = false);
    parameter Real V2_L = 0.2 annotation(Evaluate = false);
    parameter Real B_oil = 1.5e9 annotation(Evaluate = false);
    parameter Real dpV10_nom_bar = 26 annotation(Evaluate = false);
    parameter Real dpV10_c_bar = 23.8 annotation(Evaluate = false);
    parameter Real load_tau = 0.08 annotation(Evaluate = false);
    parameter Real load_gain = 3 annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 annotation(Evaluate = false);
    parameter Real p0_bar = 130 annotation(Evaluate = false);
    parameter Real T_wall_C = 36 annotation(Evaluate = false);
    parameter Real b_gas = 3.5e-9 annotation(Evaluate = false);
    parameter Real tau_th = 3 annotation(Evaluate = false);
    parameter Real k_d_bar = 0 annotation(Evaluate = false);
    parameter Real vn = 0 annotation(Evaluate = false);
    parameter Real leak_d_mm = 0 annotation(Evaluate = false);
    parameter Real G_base = 0 annotation(Evaluate = false);
    parameter Real valve_lag = 0 annotation(Evaluate = false);
    parameter Real valve_tau = 0.035 annotation(Evaluate = false);
    parameter Real p_start_bar = 148 annotation(Evaluate = false);
    parameter Real t_close = 0 annotation(Evaluate = false);
    parameter Real p2_start_bar = 0 annotation(Evaluate = false);
    parameter Real t_cmd = 9.32 annotation(Evaluate = false);
    parameter Real L1 = 117.4 annotation(Evaluate = false);
    parameter Real L2 = 127.4 annotation(Evaluate = false);
    parameter Real L3 = 137.3 annotation(Evaluate = false);
    parameter Real L4 = 127.4 annotation(Evaluate = false);
    parameter Real L5 = 122.3 annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm);
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);
    Orifice2 leakO(K = 0.6 * 3.14159265 / 4 * (leak_d_mm * 1e-3) ^ 2 * sqrt(2 / 870), dp_c = 0);
    LaminarLeak leakB(G = G_base);
    Orifice2 v10(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5);
    LoadValve v11(Kl = load_gain * Q_lpm / 60000 / 120e5, tau = load_tau);
    Node node2(n_ports = 2, hasAcc = false, V_line = V2_L * 1e-3, B_oil = B_oil, p_start = (p2_start_bar + 1) * 1e5);
    OpenHydraulics.Basic.OpenTank tank1(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank2(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank3(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank4(p_const = 1e5);
    Real p2_bar = node2.P / 1e5 - 1 "PS2";
    Real fs1_lpm = v10.q * 60000 "FS1";
    Real sched "load set pressure [bar]";
  equation
    leakO.x = 1;
    sched = if time < t_close then L5 else if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 else if time < 39 then L3 else if time < 49 then L4 else L5;
    v10.x = if time < t_close then 1 - time / max(t_close, 1e-6) else if time < t_cmd + valve_lag then 0 else min(1, (time - t_cmd - valve_lag) / valve_tau);
    v11.p_set = 1e5 * sched;
    connect(relief.port_b, tank1.port);
    connect(leakO.port_b, tank2.port);
    connect(leakB.port_b, tank4.port);
    connect(v10.port_b, node2.port[1]);
    connect(v11.port_a, node2.port[2]);
    connect(v11.port_b, tank3.port);
  end GenBase;

  model GenDual "topology T1: pump node 1 (PS1, accumulator A) -> long line (laminar resistance) -> node 3 (PS3, accumulator B) -> V10 -> node 2 (PS2) -> load"
    extends GenBase;
    parameter Real V0B_L = 0.6 annotation(Evaluate = false);
    parameter Real p0B_bar = 130 annotation(Evaluate = false);
    parameter Real G_line = 1e-10 "line conductance [m3/s/Pa]" annotation(Evaluate = false);
    parameter Real V3_L = 0.2 annotation(Evaluate = false);
    DiaAccNode node1(n_ports = 5, V_line = V_line_L * 1e-3, B_oil = B_oil, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    DiaAccNode node3(n_ports = 2, V_line = V3_L * 1e-3, B_oil = B_oil, V0 = V0B_L * 1e-3, p0 = (p0B_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    LaminarLeak line(G = G_line);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p3_bar = node3.P / 1e5 - 1 "PS3 (accumulator B)";
  equation
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(leakO.port_a, node1.port[3]);
    connect(leakB.port_a, node1.port[4]);
    connect(line.port_a, node1.port[5]);
    connect(line.port_b, node3.port[1]);
    connect(v10.port_a, node3.port[2]);
  end GenDual;

  model GenBranch "topology T2: node 1 (PS1, accumulator) feeds the main branch (V10 -> node 2 PS2 -> load V11) and a second branch (V10b -> node 4 PS4 -> load V11b)"
    extends GenBase;
    parameter Real valve_lagB = 0 annotation(Evaluate = false);
    parameter Real valve_tauB = 0.035 annotation(Evaluate = false);
    parameter Real t_cmdB = 9.8 annotation(Evaluate = false);
    parameter Real dLB = 0 "branch B load offset [bar]" annotation(Evaluate = false);
    parameter Real load_gainB = 1.5 annotation(Evaluate = false);
    parameter Real V4_L = 0.2 annotation(Evaluate = false);
    DiaAccNode node1(n_ports = 6, V_line = V_line_L * 1e-3, B_oil = B_oil, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    Orifice2 v10b(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5);
    LoadValve v11b(Kl = load_gainB * Q_lpm / 60000 / 120e5, tau = load_tau);
    Node node4(n_ports = 2, hasAcc = false, V_line = V4_L * 1e-3, B_oil = B_oil, p_start = 1e5);
    OpenHydraulics.Basic.OpenTank tank5(p_const = 1e5);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p3_bar = node4.P / 1e5 - 1 "PS4 (branch B)";
  equation
    v10b.x = if time < t_cmdB + valve_lagB then 0 else min(1, (time - t_cmdB - valve_lagB) / valve_tauB);
    v11b.p_set = 1e5 * (if time < t_cmdB then 0 else max(0, sched + dLB));
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(leakO.port_a, node1.port[3]);
    connect(leakB.port_a, node1.port[4]);
    connect(v10.port_a, node1.port[5]);
    connect(v10b.port_a, node1.port[6]);
    connect(v10b.port_b, node4.port[1]);
    connect(v11b.port_a, node4.port[2]);
    connect(v11b.port_b, tank5.port);
  end GenBranch;

  model GenSeries "topology T3: node 1 (PS1, accumulator) -> series restriction (filter / check valve) -> node 5 (PS5) -> V10 -> node 2 (PS2) -> load"
    extends GenBase;
    parameter Real K_ser = 1e-6 "series restriction q = K sqrt(dp)" annotation(Evaluate = false);
    parameter Real dp_c_ser_bar = 2 annotation(Evaluate = false);
    parameter Real V5_L = 0.1 annotation(Evaluate = false);
    DiaAccNode node1(n_ports = 5, V_line = V_line_L * 1e-3, B_oil = B_oil, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = (p_start_bar + 1) * 1e5);
    Orifice2 ser(K = K_ser, dp_c = dp_c_ser_bar * 1e5);
    Node node5(n_ports = 2, hasAcc = false, V_line = V5_L * 1e-3, B_oil = B_oil, p_start = (p_start_bar - dp_c_ser_bar + 1) * 1e5);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p3_bar = node5.P / 1e5 - 1 "PS5 (after restriction)";
  equation
    ser.x = 1;
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(leakO.port_a, node1.port[3]);
    connect(leakB.port_a, node1.port[4]);
    connect(ser.port_a, node1.port[5]);
    connect(ser.port_b, node5.port[1]);
    connect(v10.port_a, node5.port[2]);
  end GenSeries;

  model CycleReal "same circuit as Cycle, but node 1 is the realistic accumulator"
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    parameter Real Q_lpm = 7.49 annotation(Evaluate = false);
    parameter Real V0_L = 0.6 annotation(Evaluate = false);
    parameter Real V_line_L = 0.14 annotation(Evaluate = false);
    parameter Real V2_L = 0.2 annotation(Evaluate = false);
    parameter Real dpV10_nom_bar = 26 annotation(Evaluate = false);
    parameter Real dpV10_c_bar = 23.8 annotation(Evaluate = false);
    parameter Real load_tau = 0.08 annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 annotation(Evaluate = false);
    parameter Real p0_bar = 130 "precharge at oil temperature [bar gauge]" annotation(Evaluate = false);
    parameter Real T_oil_C = 36 annotation(Evaluate = false);
    parameter Real b_gas = 3.5e-9 annotation(Evaluate = false);
    parameter Real tau_th = 3 annotation(Evaluate = false);
    parameter Real k_d_bar = 10 annotation(Evaluate = false);
    parameter Real valve_lag = 0 annotation(Evaluate = false);
    parameter Real valve_tau = 0.05 annotation(Evaluate = false);
    parameter Real leak_lpm_per_100bar = 0 annotation(Evaluate = false);
    parameter Real p_start_bar = 151.5 annotation(Evaluate = false);
    parameter Real t_cmd = 9.32 annotation(Evaluate = false);
    parameter Real L1 = 117.4 annotation(Evaluate = false);
    parameter Real L2 = 127.4 annotation(Evaluate = false);
    parameter Real L3 = 137.3 annotation(Evaluate = false);
    parameter Real L4 = 127.4 annotation(Evaluate = false);
    parameter Real L5 = 122.3 annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm) annotation(Placement(transformation(extent = {{-190, -15}, {-160, 15}})));
    RealAccNode node1(n_ports = 4, V_line = V_line_L * 1e-3, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, Tw = T_oil_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, p_start = (p_start_bar + 1) * 1e5) annotation(Placement(transformation(extent = {{-130, 30}, {-90, 80}})));
    Node node2(n_ports = 2, hasAcc = false, V_line = V2_L * 1e-3, p_start = 1e5) annotation(Placement(transformation(extent = {{10, 30}, {30, 50}})));
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000) annotation(Placement(transformation(extent = {{-95, -60}, {-65, -30}}, rotation = -90)));
    LaminarLeak leak(G = leak_lpm_per_100bar / 60000 / 100e5) annotation(Placement(transformation(extent = {{-150, -60}, {-120, -30}}, rotation = -90)));
    Orifice2 v10(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5) annotation(Placement(transformation(extent = {{-45, -15}, {-15, 15}})));
    LoadValve v11(Kl = 3 * Q_lpm / 60000 / 120e5, tau = load_tau) annotation(Placement(transformation(extent = {{55, -15}, {85, 15}})));
    OpenHydraulics.Basic.OpenTank tank1(p_const = 1e5) annotation(Placement(transformation(extent = {{-95, -110}, {-65, -80}})));
    OpenHydraulics.Basic.OpenTank tank2(p_const = 1e5) annotation(Placement(transformation(extent = {{-150, -110}, {-120, -80}})));
    OpenHydraulics.Basic.OpenTank tank3(p_const = 1e5) annotation(Placement(transformation(extent = {{105, -60}, {135, -30}})));
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p2_bar = node2.P / 1e5 - 1 "PS2";
    Real fs1_lpm = v10.q * 60000 "FS1";
    Real Tgas_C = node1.Tg - 273.15;
  equation
    v10.x = if time < t_cmd + valve_lag then 0 else min(1, (time - t_cmd - valve_lag) / valve_tau);
    v11.p_set = 1e5 * (if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 else if time < 39 then L3 else if time < 49 then L4 else L5);
    connect(pump.port, node1.port[1]) annotation(Line(points = {{-160, 0}, {-110, 0}, {-110, 55}}, color = {0, 0, 255}, thickness = 0.5));
    connect(relief.port_a, node1.port[2]) annotation(Line(points = {{-80, -30}, {-80, 0}, {-110, 0}, {-110, 55}}, color = {0, 0, 255}, thickness = 0.5));
    connect(relief.port_b, tank1.port) annotation(Line(points = {{-80, -60}, {-80, -80}}, color = {0, 0, 255}, thickness = 0.5));
    connect(leak.port_a, node1.port[3]) annotation(Line(points = {{-135, -30}, {-135, 0}, {-110, 0}, {-110, 55}}, color = {0, 0, 255}, thickness = 0.5));
    connect(leak.port_b, tank2.port) annotation(Line(points = {{-135, -60}, {-135, -80}}, color = {0, 0, 255}, thickness = 0.5));
    connect(v10.port_a, node1.port[4]) annotation(Line(points = {{-45, 0}, {-110, 0}, {-110, 55}}, color = {0, 0, 255}, thickness = 0.5));
    connect(v10.port_b, node2.port[1]) annotation(Line(points = {{-15, 0}, {20, 0}, {20, 40}}, color = {0, 0, 255}, thickness = 0.5));
    connect(v11.port_a, node2.port[2]) annotation(Line(points = {{55, 0}, {20, 0}, {20, 40}}, color = {0, 0, 255}, thickness = 0.5));
    connect(v11.port_b, tank3.port) annotation(Line(points = {{85, 0}, {120, 0}, {120, -30}}, color = {0, 0, 255}, thickness = 0.5));
    annotation(Diagram(coordinateSystem(extent = {{-200, -130}, {160, 110}}), graphics = {Text(extent = {{-200, 108}, {160, 90}}, textString = "ZeMA-like hydraulic work cycle (HydCycle.CycleReal)", fontSize = 9), Text(extent = {{-102, 22}, {-62, 8}}, textString = "PS1", textColor = {255, 0, 0}), Text(extent = {{24, 22}, {54, 8}}, textString = "PS2", textColor = {255, 0, 0}), Text(extent = {{-12, 12}, {18, 4}}, textString = "FS1 ->", textColor = {255, 0, 0}), Text(extent = {{-62, -34}, {-20, -56}}, textString = "relief 191.5 bar"), Text(extent = {{-198, -34}, {-152, -56}}, textString = "pump internal leak"), Text(extent = {{-60, -18}, {0, -40}}, textString = "V10: open at 9.32 s + lag"), Text(extent = {{40, -18}, {110, -40}}, textString = "V11 load: 5 pressure steps"), Text(extent = {{-200, -116}, {160, -128}}, textString = "specs: accumulator V0, pump Q; faults: precharge p0, V10 lag, leak conductance; oil temperature")}));
  end CycleReal;

  model PumpSource
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real Q_lpm = 7.5 annotation(Evaluate = false);
    OpenHydraulics.Interfaces.FluidPort port annotation(Placement(transformation(extent = {{90, -10}, {110, 10}})));
  equation
    port.m_flow = -Q_lpm / 60000 * oil.density(port.p);
    annotation(Icon(graphics = {Ellipse(extent = {{-80, 80}, {80, -80}}, lineColor = {0, 0, 0}, fillColor = {255, 255, 255}, fillPattern = FillPattern.Solid, lineThickness = 0.5), Polygon(points = {{-20, 60}, {60, 0}, {-20, -60}, {-20, 60}}, fillColor = {0, 0, 0}, fillPattern = FillPattern.Solid), Line(points = {{80, 0}, {100, 0}}), Text(extent = {{-100, -85}, {100, -125}}, textString = "%name")}));
  end PumpSource;

  model Orifice2 "turbulent orifice with opening x in [0,1], regularised near dp = 0"
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real K = 1e-8 "q = K x sqrt(dp) [m3/s/sqrt(Pa)]" annotation(Evaluate = false);
    parameter SI.Pressure dp_reg = 1e4;
    parameter SI.Pressure dp_c = 0 "fixed cracking drop in series (check valve / filter)" annotation(Evaluate = false);
    input Real x;
    OpenHydraulics.Interfaces.FluidPort port_a annotation(Placement(transformation(extent = {{-110, -10}, {-90, 10}})));
    OpenHydraulics.Interfaces.FluidPort port_b annotation(Placement(transformation(extent = {{90, -10}, {110, 10}})));
    Real q "volume flow a->b [m3/s]";
    SI.Pressure dp = port_a.p - port_b.p;
    SI.Pressure dpe = max(0, dp - dp_c);
  equation
    q = K * x * dpe / sqrt(dpe + dp_reg);
    port_a.m_flow = oil.density(port_a.p) * q;
    port_a.m_flow + port_b.m_flow = 0;
    annotation(Icon(graphics = {Polygon(points = {{-90, 50}, {0, 0}, {-90, -50}, {-90, 50}}, lineColor = {0, 0, 0}, fillColor = {255, 255, 255}, fillPattern = FillPattern.Solid), Polygon(points = {{90, 50}, {0, 0}, {90, -50}, {90, 50}}, lineColor = {0, 0, 0}, fillColor = {255, 255, 255}, fillPattern = FillPattern.Solid), Line(points = {{0, 0}, {0, 70}}), Rectangle(extent = {{-25, 95}, {25, 70}}), Text(extent = {{-100, -55}, {100, -95}}, textString = "%name")}));
  end Orifice2;

  model LaminarLeak
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real G = 0 annotation(Evaluate = false);
    OpenHydraulics.Interfaces.FluidPort port_a annotation(Placement(transformation(extent = {{-110, -10}, {-90, 10}})));
    OpenHydraulics.Interfaces.FluidPort port_b annotation(Placement(transformation(extent = {{90, -10}, {110, 10}})));
  equation
    port_a.m_flow = oil.density(port_a.p) * G * (port_a.p - port_b.p);
    port_a.m_flow + port_b.m_flow = 0;
    annotation(Icon(graphics = {Line(points = {{-90, 0}, {-30, 0}}), Line(points = {{30, 0}, {90, 0}}), Line(points = {{-30, 40}, {-10, 0}, {-30, -40}}, smooth = Smooth.Bezier), Line(points = {{30, 40}, {10, 0}, {30, -40}}, smooth = Smooth.Bezier), Text(extent = {{-100, -50}, {100, -90}}, textString = "%name")}));
  end LaminarLeak;

  model LoadValve "proportional pressure-relief load: q = Kl * max(0, p - p_set(t))"
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real Kl = 1e-10 annotation(Evaluate = false);
    parameter Real tau = 0.08 "opening dynamics of the load valve [s]" annotation(Evaluate = false);
    parameter SI.Pressure dp_band = 10e5 "pressure band from closed to fully open";
    input Real p_set "absolute set pressure";
    OpenHydraulics.Interfaces.FluidPort port_a annotation(Placement(transformation(extent = {{-110, -10}, {-90, 10}})));
    OpenHydraulics.Interfaces.FluidPort port_b annotation(Placement(transformation(extent = {{90, -10}, {110, 10}})));
    Real q;
    Real yv(start = 0, fixed = true) "valve opening";
  equation
    der(yv) = (max(0, min(1, (port_a.p - port_b.p - p_set) / dp_band)) - yv) / tau;
    q = Kl * yv * (port_a.p - port_b.p);
    port_a.m_flow = oil.density(port_a.p) * q;
    port_a.m_flow + port_b.m_flow = 0;
    annotation(Icon(graphics = {Rectangle(extent = {{-80, 50}, {80, -50}}, lineColor = {0, 0, 0}, fillColor = {255, 255, 255}, fillPattern = FillPattern.Solid), Line(points = {{-60, -40}, {60, 40}}, arrow = {Arrow.None, Arrow.Filled}), Line(points = {{-90, 0}, {-80, 0}}), Line(points = {{80, 0}, {90, 0}}), Text(extent = {{-100, -55}, {100, -95}}, textString = "%name")}));
  end LoadValve;

  model Cycle
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    // specs
    parameter Real Q_lpm = 7.49 annotation(Evaluate = false);
    parameter Real V0_L = 0.77 "effective gas volume [L]" annotation(Evaluate = false);
    parameter Real n = 1.515 annotation(Evaluate = false);
    parameter Real V_line_L = 0.14 annotation(Evaluate = false);
    parameter Real V2_L = 0.2 "line volume behind V10 [L]" annotation(Evaluate = false);
    parameter Real dpV10_nom_bar = 26 "V10 pressure drop at nominal flow [bar]" annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 annotation(Evaluate = false);
    // condition
    parameter Real p0_bar = 130 "precharge at gas temperature [bar gauge]" annotation(Evaluate = false);
    parameter Real valve_lag = 0 "extra V10 opening delay [s]" annotation(Evaluate = false);
    parameter Real valve_tau = 0.05 "V10 opening time [s]" annotation(Evaluate = false);
    parameter Real leak_lpm_per_100bar = 0 "pump internal leakage at this oil temperature" annotation(Evaluate = false);
    parameter Real p_start_bar = 151.5 annotation(Evaluate = false);
    parameter Real t_cmd = 9.3 "V10 open command [s]" annotation(Evaluate = false);
    // load schedule (PS2 set pressures, bar gauge)
    parameter Real L1 = 120.6 annotation(Evaluate = false);
    parameter Real L2 = 130.6 annotation(Evaluate = false);
    parameter Real L3 = 140.5 annotation(Evaluate = false);
    parameter Real L4 = 130.6 annotation(Evaluate = false);
    parameter Real L5 = 125.5 annotation(Evaluate = false);
    parameter Real leak_d_mm = 0 "pump leakage orifice diameter [mm] (turbulent, Cd 0.6); 0 = none" annotation(Evaluate = false);
    parameter Real Cd_leak = 0.6 annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm);
    Node node1(n_ports = 5, V_line = V_line_L * 1e-3, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, n = n, p_start = (p_start_bar + 1) * 1e5);
    Orifice2 leakO(K = Cd_leak * 3.14159265 / 4 * (leak_d_mm * 1e-3) ^ 2 * sqrt(2 / 870), dp_c = 0);
    OpenHydraulics.Basic.OpenTank tank4(p_const = 1e5);
    Node node2(n_ports = 2, hasAcc = false, V_line = V2_L * 1e-3, p_start = 1e5);
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);
    LaminarLeak leak(G = leak_lpm_per_100bar / 60000 / 100e5);
    parameter Real dpV10_c_bar = 23.8 "fixed drop in the V10 path [bar]" annotation(Evaluate = false);
    parameter Real load_tau = 0.08 annotation(Evaluate = false);
    Orifice2 v10(K = Q_lpm / 60000 / sqrt((dpV10_nom_bar - dpV10_c_bar) * 1e5), dp_c = dpV10_c_bar * 1e5);
    LoadValve v11(Kl = 3 * Q_lpm / 60000 / 120e5, tau = load_tau);
    OpenHydraulics.Basic.OpenTank tank1(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank2(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tank3(p_const = 1e5);
    Real p1_bar = node1.P / 1e5 - 1 "PS1";
    Real p2_bar = node2.P / 1e5 - 1 "PS2";
    Real fs1_lpm = v10.q * 60000 "FS1 (flow through V10)";
  equation
    leakO.x = 1;
    connect(leakO.port_a, node1.port[5]);
    connect(leakO.port_b, tank4.port);
    v10.x = if time < t_cmd + valve_lag then 0 else min(1, (time - t_cmd - valve_lag) / valve_tau);
    v11.p_set = 1e5 * (if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 else if time < 39 then L3 else if time < 49 then L4 else L5);
    connect(pump.port, node1.port[1]);
    connect(relief.port_a, node1.port[2]);
    connect(relief.port_b, tank1.port);
    connect(leak.port_a, node1.port[3]);
    connect(leak.port_b, tank2.port);
    connect(v10.port_a, node1.port[4]);
    connect(v10.port_b, node2.port[1]);
    connect(v11.port_a, node2.port[2]);
    connect(v11.port_b, tank3.port);
  end Cycle;
end HydCycle;
