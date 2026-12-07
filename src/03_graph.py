import osmnx as ox, networkx as nx, pandas as pd, geopandas as gpd, numpy as np, pickle, json

G = ox.load_graphml("data/processed/roads.graphml")
G = ox.add_edge_speeds(G); G = ox.add_edge_travel_times(G)
zones = gpd.read_file("data/processed/zones.gpkg")
shel = gpd.read_file("data/processed/shelters.gpkg")
closed = pd.read_csv("data/processed/closed_edges.csv")

zn = ox.distance.nearest_nodes(G, zones.geometry.x.values, zones.geometry.y.values)
sn = ox.distance.nearest_nodes(G, shel.geometry.x.values, shel.geometry.y.values)
print("zones:", len(zn), "| shelters:", len(sn))

def tau_matrix(Gv):
    Gr = Gv.reverse(copy=False)
    T = {}
    for s, node in enumerate(sn):
        dist = nx.single_source_dijkstra_path_length(Gr, node, weight="travel_time")
        for z, zk in enumerate(zn):
            if zk in dist:
                T[(z, s)] = dist[zk] / 60.0
    return T

views = {"open": G}
for rule in ["strict", "middle"]:
    Gv = G.copy()
    rem = [tuple(r) for r in closed.loc[closed[rule], ["u", "v", "key"]].to_numpy()]
    Gv.remove_edges_from(rem)
    views[rule] = Gv

T = {k: tau_matrix(v) for k, v in views.items()}
reach = {k: {z for (z, s) in t} for k, t in T.items()}
pop = zones["pop"].to_numpy()
res = {"zones": len(zn), "shelters": len(sn), "total_pop": int(pop.sum())}
print("zones with no route to any shelter even on open roads:", len(zn) - len(reach["open"]),
      "| people:", int(pop[[z for z in range(len(zn)) if z not in reach["open"]]].sum()))
for rule in ["strict", "middle"]:
    iso = sorted(reach["open"] - reach[rule])
    res[rule] = {"newly_isolated_zones": len(iso), "newly_isolated_people": int(pop[iso].sum()),
                 "median_tau_min": round(float(np.median(list(T[rule].values()))), 1)}
    print(rule, res[rule])
pickle.dump({"T": T, "zn": zn, "sn": sn}, open("data/processed/tau.pkl", "wb"))
json.dump(res, open("out/step3.json", "w"), indent=2)
