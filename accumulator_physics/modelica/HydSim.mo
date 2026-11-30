package HydSim "ZeMA-like hydraulic charging circuit with variable specs (uses OpenHydraulics 2.0.0)"
  import SI = Modelica.Units.SI;

  model AccNode "Pressure node = line oil volume + polytropic gas accumulator (p V^n = const)"
    extends OpenHydraulics.Interfaces.NPort;
    parameter SI.Volume V_line = 0.5e-3 "oil volume of lines/manifold" annotation(Evaluate = false);
    parameter SI.BulkModulus B_oil = 1.5e9 "effective bulk modulus" annotation(Evaluate = false);
    parameter SI.Volume V0 = 0.6e-3 "accumulator gas volume at precharge" annotation(Evaluate = false);
    parameter SI.AbsolutePressure p0 = 131e5 "precharge (absolute)" annotation(Evaluate = false);
    parameter Real n = 1.4 "polytropic exponent" annotation(Evaluate = false);
    parameter SI.AbsolutePressure p_start = 152.5e5 "initial pressure (absolute)" annotation(Evaluate = false);
    SI.AbsolutePressure P(start = p_start, fixed = true) "node pressure";
    Real C "total hydraulic capacitance [m3/Pa]";
    SI.Volume V_oil_acc "oil stored in accumulator";
  equation
    C = V_line / B_oil + (if P > p0 then V0 / (n * P) * (p0 / P) ^ (1 / n) else 0);
    V_oil_acc = if P > p0 then V0 * (1 - (p0 / P) ^ (1 / n)) else 0;
    oil.density(P) * C * der(P) = sum(port.m_flow);
    for i in 1:n_ports loop
      p[i] = P;
    end for;
  end AccNode;

  model ChargeCircuit "pump -> accumulator node -> relief valve -> tank; V10 closed (charging phase)"
    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);
    parameter Real Q_lpm = 7.5 "pump flow [L/min]" annotation(Evaluate = false);
    parameter Real V0_L = 0.6 "accumulator gas volume [L]" annotation(Evaluate = false);
    parameter Real p0_bar = 130 "precharge [bar gauge]" annotation(Evaluate = false);
    parameter Real n = 1.4 annotation(Evaluate = false);
    parameter Real p_start_bar = 151.5 "pressure at cycle start [bar gauge]" annotation(Evaluate = false);
    parameter Real p_relief_bar = 191.5 "relief cracking pressure [bar gauge]" annotation(Evaluate = false);
    parameter Real leak_lpm_per_100bar = 0 "pump internal leakage (laminar) [L/min per 100 bar]" annotation(Evaluate = false);
    PumpSource pump(Q_lpm = Q_lpm);
    AccNode node(n_ports = 3, V0 = V0_L * 1e-3, p0 = (p0_bar + 1) * 1e5, n = n, p_start = (p_start_bar + 1) * 1e5);
    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);
    OpenHydraulics.Basic.OpenTank tank(p_const = 1e5);
    OpenHydraulics.Basic.OpenTank tankLeak(p_const = 1e5);
    LaminarLeak leak(G = leak_lpm_per_100bar / 60000 / 100e5);
    Real p_bar = node.P / 1e5 - 1 "node pressure [bar gauge] (= PS1)";
  equation
    connect(pump.port, node.port[1]);
    connect(relief.port_a, node.port[2]);
    connect(relief.port_b, tank.port);
    connect(leak.port_a, node.port[3]);
    connect(leak.port_b, tankLeak.port);
  end ChargeCircuit;

  model PumpSource "ideal constant-flow pump; flow is a runtime-overridable parameter"
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real Q_lpm = 7.5 "delivered flow [L/min]" annotation(Evaluate = false);
    OpenHydraulics.Interfaces.FluidPort port;
  equation
    port.m_flow = -Q_lpm / 60000 * oil.density(port.p);
  end PumpSource;

  model LaminarLeak "q = G * dp (laminar internal leakage)"
    extends OpenHydraulics.Interfaces.PartialFluidComponent;
    parameter Real G = 0 "conductance [m3/(s Pa)]";
    OpenHydraulics.Interfaces.FluidPort port_a;
    OpenHydraulics.Interfaces.FluidPort port_b;
  equation
    port_a.m_flow = oil.density(port_a.p) * G * (port_a.p - port_b.p);
    port_a.m_flow + port_b.m_flow = 0;
  end LaminarLeak;
end HydSim;

