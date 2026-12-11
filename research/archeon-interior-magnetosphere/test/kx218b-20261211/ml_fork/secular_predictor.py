"""Expose the analytic and learned between-event orbital predictions with explicit solver attribution."""
import numpy as np
from secular_orbits import SCHEMA,initial,run
from train_secular import predict


def short_direct(cfg,times):
    import rebound
    import reboundx
    yr=365.25
    gm=1.3271244004127942e11*86400**2/149597870.7**3
    bodies=sorted(cfg["bodies"],key=lambda b:b["a_au"])
    rows=np.empty((len(times),len(bodies),6));xyz=np.empty((len(times),len(bodies),3))
    for sign in (-1,1):
        sim=rebound.Simulation();sim.G=gm;star=cfg["star"]
        sim.add(m=star["mass_msun"],r=star["radius_au"])
        for b in bodies:
            sim.add(primary=sim.particles[0],m=b["mass_msun"],r=b["radius_au"],a=b["a_au"],e=b["e"],inc=b["inc_rad"],
                    Omega=b["node_rad"],omega=b["omega_rad"],M=b["M_rad"])
        sim.move_to_com();sim.integrator="ias15";sim.ri_ias15.epsilon=1e-12;sim.dt=sign*.4
        sim.collision="direct";sim.collision_resolve="halt"
        extras=None
        if cfg.get("forces")=="solar_1pn":
            extras=reboundx.Extras(sim);force=extras.load_force("gr");force.params["c"]=299792.458*86400/149597870.7
            extras.add_force(force)
        selection=np.flatnonzero(times<0 if sign<0 else times>=0)
        for ix in selection[np.argsort(abs(times[selection]))]:
            try:sim.integrate(float(times[ix])*yr)
            except rebound.Collision:
                return dict(status="directly_observed_surface_contact",years_from_epoch=sim.t/yr,
                            solver="direct_ias15",direct_time_fraction=1.,learned_time_fraction=0.)
            sun=sim.particles[0]
            for k,p in enumerate(list(sim.particles)[1:]):
                o=p.orbit(primary=sun);half=np.sin(o.inc/2.)
                rows[ix,k]=[o.a,o.e*np.cos(o.pomega),o.e*np.sin(o.pomega),half*np.cos(o.Omega),half*np.sin(o.Omega),o.l]
                xyz[ix,k]=np.subtract(p.xyz,sun.xyz)
    return dict(status="short_direct_phase_segment",solver="direct_ias15",direct_time_fraction=1.,learned_time_fraction=0.,
                ids=[b["id"] for b in bodies],years_from_epoch=times.tolist(),orbits=rows.tolist(),positions_au=xyz.tolist())


def evaluate_segment(path,request):
    cfg=request["system"];times=np.asarray(request["years_from_epoch"],dtype=float)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all():raise ValueError("supply finite sample times")
    if cfg.get("disk_members") or cfg.get("field_mass_msun",0)!=0:
        return dict(status="requires_field_coupled_propagation",model_time_fraction=0.)
    if cfg.get("forces","newtonian") not in ("newtonian","solar_1pn"):
        return dict(status="unsupported_force_inventory",model_time_fraction=0.)
    a,q,orb=initial(cfg);mode=request.get("mode","auto")
    if mode in ("auto","direct") and np.max(abs(times))<=100:
        return short_direct(cfg,times)
    if len(q)!=8 or np.max(np.linalg.norm(orb[:,1:3],axis=1))>=.3:
        return dict(status="outside_trained_secular_architecture",model_time_fraction=0.)
    if mode=="auto":
        e=np.linalg.norm(orb[:,1:3],axis=1)
        if np.any(a[1:]*(1-e[1:])<=a[:-1]*(1+e[:-1])):
            return dict(status="requires_close_encounter_integration",direct_time_fraction=0.,learned_time_fraction=0.)
        mode="learned"
    if mode not in ("theory","learned"):raise ValueError("unknown secular prediction mode")
    learner=None
    if mode=="learned":
        with np.load(path,allow_pickle=False) as f:
            if str(f["schema"])!=SCHEMA:raise ValueError("incompatible secular checkpoint")
            coeff={k:f[k] for k in ("mean","scale","coef","intercept","shrink")}
        learner=lambda x:predict(coeff,x)
    values,cart,freq=run(cfg,times,learner)
    return dict(status="research_secular_segment",solver="secular_theory" if learner is None else "secular_theory_plus_learned_frequency",
                learned_time_fraction=float(learner is not None),direct_time_fraction=0.,years_from_epoch=times.tolist(),
                ids=[r["id"] for r in sorted(cfg["bodies"],key=lambda r:r["a_au"])],
                orbital_columns=["a_au","e_cos_varpi","e_sin_varpi","sin_half_i_cos_node","sin_half_i_sin_node","mean_longitude_rad"],
                orbits=values.tolist(),positions_au=cart.tolist(),frequencies_arcsec_year=freq.tolist(),
                conditioning="osculating initial elements; fixed semimajor axes; orbital solution conditional on remaining outside an encounter",
                short_period_model="mean-longitude Kepler drift; no fitted correction to short-period phase")
