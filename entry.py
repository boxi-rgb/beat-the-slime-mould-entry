"""Beat the slime mould: design a railway from population alone.

Method, in one recipe for every city:
1. Estimate how strict the hidden real railway is likely to be (people near
   track, detour, cut-off share) from population size, concentration and
   spread, and set targets with a safety margin.
2. Build two starting networks: (a) greedy long straight corridors chosen by
   uncovered population per km, unioned with the Gabriel graph of the peaks;
   (b) a Delaunay graph over peaks plus dense-area centres, pruned by
   coverage loss per km under detour / bridge constraints.
3. Improve each by deterministic local search (remove / add / bend / move /
   insert / shortcut) minimising track length plus steep penalties for
   missing the targets, and keep the better objective.

Deterministic: fixed step counts, no randomness, no internet, no city files.
Only numpy and scipy are used.
"""
import json, math, sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra as sp_dij



def select_nodes(city, total=130, sep=2.0):
    X=np.array(city["people"],float); P=np.array(city["peaks"],float)
    tree=cKDTree(X[:,:2])
    balls=tree.query_ball_point(X[:,:2],1.0)
    smooth=np.array([X[b,2].sum() for b in balls])
    order=np.argsort(-smooth)
    pts=list(P)
    for i in order:
        if len(pts)>=total: break
        p=X[i,:2]
        if np.min(np.hypot(np.array(pts)[:,0]-p[0],np.array(pts)[:,1]-p[1]))>sep:
            pts.append(p.copy())
    return np.array(pts), X, P

def bridges_and_peak_km(n, edges, peakset):
    adj=[[] for _ in range(n)]
    for idx,(a,b) in enumerate(edges):
        adj[a].append((b,idx)); adj[b].append((a,idx))
    disc=[-1]*n; low=[0]*n; br=[]; timer=[0]
    import sys; sys.setrecursionlimit(100000)
    def dfs(u,pe):
        disc[u]=low[u]=timer[0]; timer[0]+=1
        for v,idx in adj[u]:
            if idx==pe: continue
            if disc[v]==-1:
                dfs(v,idx); low[u]=min(low[u],low[v])
                if low[v]>disc[u]: br.append(idx)
            else: low[u]=min(low[u],disc[v])
    for u in range(n):
        if disc[u]==-1 and adj[u]: dfs(u,-1)
    return set(br), adj

def peak_bridge_km(nodes, edges, npeaks):
    # km of bridges separating peaks (assume all peaks counted: conservative)
    br,adj=bridges_and_peak_km(len(nodes),edges,set(range(npeaks)))
    if not br: return 0.0
    part={}; pid=0
    for u in range(len(nodes)):
        if u in part or not adj[u]: continue
        stack=[u]; part[u]=pid
        while stack:
            x=stack.pop()
            for v,idx in adj[x]:
                if idx in br or v in part: continue
                part[v]=pid; stack.append(v)
        pid+=1
    held=[0]*pid
    for q in range(npeaks):
        if q in part: held[part[q]]+=1
    tree=[[] for _ in range(pid)]
    for idx in br:
        a,b=edges[idx]; w=float(np.hypot(*(nodes[a]-nodes[b])))
        tree[part[a]].append((part[b],w)); tree[part[b]].append((part[a],w))
    total=npeaks; low=0.0; seen=set()
    for s in range(pid):
        if s in seen: continue
        order=[];par={s:-1};pw={};stack=[s];seen.add(s)
        while stack:
            u=stack.pop();order.append(u)
            for v,w in tree[u]:
                if v not in par: par[v]=u;pw[v]=w;seen.add(v);stack.append(v)
        sub={u:held[u] for u in order}
        for u in reversed(order):
            if par[u]>=0:
                if 0<sub[u]<total: low+=pw[u]
                sub[par[u]]+=sub[u]
    return low

def detour_of(nodes, edges, P):
    n=len(nodes); rows=[];cols=[];w=[]
    for a,b in edges:
        d=float(np.hypot(*(nodes[a]-nodes[b]))); rows+=[a,b];cols+=[b,a];w+=[d,d]
    G=csr_matrix((w,(rows,cols)),shape=(n,n))
    D=sp_dij(G,indices=list(range(len(P))))
    straight=cdist(P,P); iu=np.triu_indices(len(P),1)
    return float(np.mean(D[iu[0],iu[1]]/straight[iu]))

def delaunay_build(city,total=130,sep=2.0,people_target=0.80,detour_target=1.30,cut_km_budget=8.0,wp=1.0):
    nodes,X,P=select_nodes(city,total,sep)
    n=len(nodes); npeaks=len(P)
    tri=Delaunay(nodes); es=set()
    for t in tri.simplices:
        for a,b in [(t[0],t[1]),(t[1],t[2]),(t[2],t[0])]: es.add((min(a,b),max(a,b)))
    D=cdist(nodes,nodes)
    M=minimum_spanning_tree(D).tocoo(); mst={(min(a,b),max(a,b)) for a,b in zip(M.row,M.col)}
    edges=sorted({e for e in es if D[e]<=20}|mst)
    # cell-edge coverage incidence
    A=nodes[[e[0] for e in edges]]; B=nodes[[e[1] for e in edges]]; AB=B-A
    denom=(AB*AB).sum(1); denom[denom==0]=1
    cover=np.zeros((len(X),len(edges)),bool)
    for s in range(0,len(X),1000):
        Pc=X[s:s+1000,:2]
        t=np.clip(np.einsum('csd,sd->cs',Pc[:,None,:]-A[None,:,:],AB)/denom[None,:],0,1)
        proj=A[None,:,:]+t[:,:,None]*AB[None,:,:]
        d=np.hypot(Pc[:,None,0]-proj[:,:,0],Pc[:,None,1]-proj[:,:,1])
        cover[s:s+1000]=d<=1.0
    alive=np.ones(len(edges),bool)
    cover_count=cover.sum(1)
    total_pop=X[:,2].sum()
    def people_near():
        return float(X[cover_count>0,2].sum()/total_pop)
    cur_detour=detour_of(nodes,edges,P)
    removed=0; banned=set()
    while True:
        idxs=np.where(alive)[0]
        if len(idxs)<=n: break
        uniq=(cover & (cover_count[:,None]==1))
        loss=(uniq*X[:,2:3]).sum(0)/total_pop
        cand=np.array([(loss[i]*wp)/max(D[edges[i]],0.1) for i in idxs])
        order=idxs[np.argsort(cand)]
        progressed=False
        for i in order:
            if i in banned: continue
            if people_near()-loss[i] < people_target:
                banned.add(i); continue
            trial=[edges[j] for j in np.where(alive)[0] if j!=i]
            if peak_bridge_km(nodes,trial,npeaks) > cut_km_budget:
                banned.add(i); continue
            nd=detour_of(nodes,trial,P)
            if nd>detour_target:
                banned.add(i); continue
            alive[i]=False; cover_count-=cover[:,i]; cur_detour=nd; removed+=1; progressed=True
            # accept a few more from same ordering before recomputing loss
            break
        if not progressed: break
    final=[edges[i] for i in np.where(alive)[0]]
    return {"nodes":nodes.tolist(),"links":[list(e) for e in final],"peaks":list(range(npeaks))}, removed

def candidate_lines(city):
    X=np.array(city["people"],float); P=np.array(city["peaks"],float)
    cands=[]
    # lines through peak pairs, extended
    for i in range(len(P)):
        for j in range(i+1,len(P)):
            d=P[j]-P[i]; L=np.hypot(*d)
            if L<6: continue
            u=d/L
            a=np.clip(P[i]-u*4,-29.9,29.9); b=np.clip(P[j]+u*4,-29.9,29.9)
            cands.append((a,b))
    # hough lines
    for deg in range(0,180,6):
        th=math.radians(deg); u=np.array([math.cos(th),math.sin(th)]); n=np.array([-u[1],u[0]])
        offs=X[:,:2]@n
        for off in np.arange(-28,28.1,1.5):
            # segment along line where pop near: project cells within1km
            m=np.abs(offs-off)<=1.0
            if X[m,2].sum()<20000: continue
            t=X[m,:2]@u
            # best contiguous window by pop/km: use quantiles
            lo,hi=np.quantile(t,0.02),np.quantile(t,0.98)
            if hi-lo<10: continue
            a=n*off+u*lo; b=n*off+u*hi
            if np.max(np.abs(a))>30 or np.max(np.abs(b))>30: continue
            cands.append((a,b))
    return X,cands

def seg_cover(X,a,b):
    ab=b-a; den=float(ab@ab) or 1
    t=np.clip(((X[:,:2]-a)@ab)/den,0,1); proj=a+t[:,None]*ab
    d=np.hypot(X[:,0]-proj[:,0],X[:,1]-proj[:,1])
    return d<=1.0

def greedy_lines(city, people_goal, max_lines=26):
    X,cands=candidate_lines(city)
    covers=[];lens=[]
    for a,b in cands:
        covers.append(seg_cover(X,a,b)); lens.append(float(np.hypot(*(b-a))))
    covers=np.array(covers); lens=np.array(lens); w=X[:,2]; tot=w.sum()
    covered=np.zeros(len(X),bool); chosen=[]
    for step in range(max_lines):
        gain=(covers & ~covered[None,:])@w
        ratio=gain/np.maximum(lens,1)
        k=int(np.argmax(ratio))
        if gain[k]<=0: break
        covered|=covers[k]; chosen.append(cands[k])
        if w[covered].sum()/tot>=people_goal: break
    return chosen, float(w[covered].sum()/tot)

def seg_intersect(a,b,c,d):
    r=b-a; s=d-c; den=r[0]*s[1]-r[1]*s[0]
    if abs(den)<1e-9: return None
    t=((c[0]-a[0])*s[1]-(c[1]-a[1])*s[0])/den
    u=((c[0]-a[0])*r[1]-(c[1]-a[1])*r[0])/den
    if 0<=t<=1 and 0<=u<=1: return t,u,a+t*r
    return None

def build_line_net(city, people_goal):
    P=np.array(city["peaks"],float)
    lines,cov=greedy_lines(city,people_goal)
    nodes=[p.copy() for p in P]  # peaks first
    node_index={}
    def get_node(p):
        key=(round(float(p[0]),3),round(float(p[1]),3))
        if key in node_index: return node_index[key]
        # check near existing non-peak node
        nodes.append(np.array(p,float)); node_index[key]=len(nodes)-1
        return len(nodes)-1
    # splits per line: list of (t, node_id or None, point)
    splits=[[(0.0,None,a.copy()),(1.0,None,b.copy())] for a,b in lines]
    for i,(a,b) in enumerate(lines):
        for j in range(i+1,len(lines)):
            c,d=lines[j]; hit=seg_intersect(a,b,c,d)
            if hit:
                t,u,p=hit; nid=get_node(p)
                splits[i].append((t,nid,p)); splits[j].append((u,nid,p))
    # peak projections
    peak_links=[]
    for pi,p in enumerate(P):
        best=None
        for i,(a,b) in enumerate(lines):
            ab=b-a; den=float(ab@ab) or 1; t=float(np.clip(((p-a)@ab)/den,0,1))
            proj=a+t*ab; dist=float(np.hypot(*(p-proj)))
            if best is None or dist<best[0]: best=(dist,i,t,proj)
        dist,i,t,proj=best
        if dist<0.05:
            splits[i].append((t,pi,p.copy()))
        elif dist<=2.5:
            nid=get_node(proj); splits[i].append((t,nid,proj)); peak_links.append((pi,nid))
        else:
            peak_links.append((pi,None))  # connect later to nearest node
    edges=set()
    for i,(a,b) in enumerate(lines):
        L=float(np.hypot(*(b-a)))
        # extra splits every 6km
        for t in np.arange(6.0/L,1.0,6.0/L):
            splits[i].append((float(t),None,a+t*(b-a)))
        ss=sorted(splits[i],key=lambda x:x[0])
        # dedupe close t
        ded=[]
        for t,nid,p in ss:
            if ded and abs(t-ded[-1][0])*L<0.15:
                if ded[-1][1] is None and nid is not None: ded[-1]=(t,nid,p)
                continue
            ded.append((t,nid,p))
        ids=[]
        for t,nid,p in ded:
            if nid is None: nid=get_node(p)
            ids.append(nid)
        for x,y in zip(ids,ids[1:]):
            if x!=y: edges.add(tuple(sorted((x,y))))
    for pi,nid in peak_links:
        if nid is not None:
            if pi!=nid: edges.add(tuple(sorted((pi,nid))))
    # connect remaining peaks + components
    nodes_arr=np.array(nodes)
    # components
    def components(edges):
        adj={}
        for a,b in edges:
            adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        seen=set(); comps=[]
        for s in range(len(nodes)):
            if s in seen: continue
            stack=[s];seen.add(s);comp=[]
            while stack:
                u=stack.pop();comp.append(u)
                for v in adj.get(u,[]):
                    if v not in seen: seen.add(v);stack.append(v)
            comps.append(comp)
        return comps
    for pi,nid in peak_links:
        if nid is None:
            # nearest node that is in main component (largest)
            comps=components(edges); main=max(comps,key=len)
            d=np.hypot(nodes_arr[main,0]-P[pi,0],nodes_arr[main,1]-P[pi,1])
            edges.add(tuple(sorted((pi,main[int(np.argmin(d))]))))
    while True:
        comps=[c for c in components(edges) if len(c)>1 or c[0]<len(P)]
        if len(comps)<=1: break
        comps.sort(key=len,reverse=True); main=comps[0]
        for comp in comps[1:]:
            best=None
            for a in comp:
                d=np.hypot(nodes_arr[main,0]-nodes_arr[a,0],nodes_arr[main,1]-nodes_arr[a,1])
                k=int(np.argmin(d))
                if best is None or d[k]<best[0]: best=(d[k],a,main[k])
            edges.add(tuple(sorted((best[1],best[2]))))
    net={"nodes":[list(map(float,p)) for p in nodes],"links":[list(e) for e in sorted(edges)],"peaks":list(range(len(P)))}
    return net,cov,len(lines)

class Opt:
    def __init__(self, city, net, pt, dt, cut_budget):
        self.X=np.array(city["people"],float); self.P=np.array(city["peaks"],float)
        self.nodes=[np.array(p,float) for p in net["nodes"]]
        self.edges=[tuple(e) for e in net["links"]]
        self.pt,self.dt,self.cut_budget=pt,dt,cut_budget
        self.total_pop=self.X[:,2].sum()
        self.cell_tree=cKDTree(self.X[:,:2])
        self._seg_cache={}
        self._people_cur=None
        self.edge_cells=[self.seg_cells(self.nodes[a],self.nodes[b]) for a,b in self.edges]
        self.cover_count=np.zeros(len(self.X),int)
        for s in self.edge_cells: self.cover_count[list(s)]+=1
        self.length=sum(float(np.hypot(*(self.nodes[a]-self.nodes[b]))) for a,b in self.edges)
    def seg_cells(self,p,q):
        key=(round(float(p[0]),3),round(float(p[1]),3),round(float(q[0]),3),round(float(q[1]),3))
        if key in self._seg_cache: return self._seg_cache[key]
        r=self._seg_cells(p,q); self._seg_cache[key]=r; return r
    def _seg_cells(self,p,q):
        # cells within 1km of segment pq (exact)
        L=float(np.hypot(*(q-p))); m=max(2,int(L/0.7)+1)
        pts=p+(q-p)*np.linspace(0,1,m)[:,None]
        cand=set()
        for ball in self.cell_tree.query_ball_point(pts,1.35): cand.update(ball)
        if not cand: return set()
        idx=np.array(sorted(cand)); C=self.X[idx,:2]; ab=q-p; den=float(ab@ab) or 1.0
        t=np.clip(((C-p)@ab)/den,0,1); proj=p+t[:,None]*ab
        d=np.hypot(C[:,0]-proj[:,0],C[:,1]-proj[:,1])
        return set(idx[d<=1.0].tolist())
    def people(self, cover_count=None):
        cc=self.cover_count if cover_count is None else cover_count
        return float(self.X[cc>0,2].sum()/self.total_pop)
    def objective(self, length, people, det, cut_km):
        return (length
            + 20000*max(0.0,self.pt-people)
            + 2500*max(0.0,det-self.dt)
            + 6.0*max(0.0,cut_km-self.cut_budget)
            - 400*min(max(0.0,people-self.pt),0.05)
            - 100*min(max(0.0,self.dt-det),0.1))
    def eval_state(self, nodes, edges, length, cover_count):
        if getattr(self,"approx",False):
            det,cut=self._cur_det,self._cur_cut
        else:
            det=detour_of(np.array(nodes),edges,self.P)
            cut=peak_bridge_km(np.array(nodes),edges,len(self.P))
        pv=cover_count if isinstance(cover_count,float) else self.people(cover_count)
        return self.objective(length,pv,det,cut),det,cut
    def people_delta(self, remove_sets, add_sets):
        # exact people fraction after removing/adding edge cell sets
        if self._people_cur is None: self._people_cur=self.people()
        delta={}
        for s in remove_sets:
            for j in s: delta[j]=delta.get(j,0)-1
        for s in add_sets:
            for j in s: delta[j]=delta.get(j,0)+1
        change=0.0
        for j,d in delta.items():
            before=self.cover_count[j]>0; after=self.cover_count[j]+d>0
            if after and not before: change+=self.X[j,2]
            elif before and not after: change-=self.X[j,2]
        return self._people_cur+change/self.total_pop
    def current(self):
        return self.eval_state(self.nodes,self.edges,self.length,self.cover_count)
    def try_remove(self,i):
        a,b=self.edges[i]; L=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        edges=self.edges[:i]+self.edges[i+1:]
        obj,det,cut=self.eval_state(self.nodes,edges,self.length-L,self.people_delta([self.edge_cells[i]],[]))
        return obj,("remove",i)
    def apply_remove(self,i):
        a,b=self.edges[i]; self.length-=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        self.cover_count[list(self.edge_cells[i])]-=1
        del self.edges[i]; del self.edge_cells[i]
    def try_add(self,a,b,pa=None,pb=None):
        # pa/pb: positions if new nodes (a or b = -1 sentinel handled by caller via nodes list copy)
        nodes=self.nodes; edges=self.edges+[(a,b)]
        L=float(np.hypot(*(nodes[a]-nodes[b])))
        cells=self.seg_cells(nodes[a],nodes[b])
        obj,det,cut=self.eval_state(nodes,edges,self.length+L,self.people_delta([],[cells]))
        return obj,("add",a,b,cells)
    def apply_add(self,a,b,cells):
        self.length+=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        self.cover_count[list(cells)]+=1
        self.edges.append((a,b)); self.edge_cells.append(cells)
    def try_bend(self,i,newp):
        a,b=self.edges[i]
        nodes=self.nodes+[newp]; nid=len(self.nodes)
        oldL=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        newL=float(np.hypot(*(newp-self.nodes[a])))+float(np.hypot(*(self.nodes[b]-newp)))
        c1=self.seg_cells(self.nodes[a],newp); c2=self.seg_cells(newp,self.nodes[b])
        edges=self.edges[:i]+self.edges[i+1:]+[(a,nid),(nid,b)]
        obj,det,cut=self.eval_state(nodes,edges,self.length-oldL+newL,self.people_delta([self.edge_cells[i]],[c1,c2]))
        return obj,("bend",i,newp,c1,c2)
    def apply_bend(self,i,newp,c1,c2):
        a,b=self.edges[i]; nid=len(self.nodes); self.nodes.append(newp)
        self.length+=float(np.hypot(*(newp-self.nodes[a])))+float(np.hypot(*(self.nodes[b]-newp)))-float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        self.cover_count[list(self.edge_cells[i])]-=1; self.cover_count[list(c1)]+=1; self.cover_count[list(c2)]+=1
        del self.edges[i]; del self.edge_cells[i]
        self.edges += [(a,nid),(nid,b)]; self.edge_cells += [c1,c2]
    def try_move(self,node,newp):
        incident=[i for i,(a,b) in enumerate(self.edges) if a==node or b==node]
        nodes=list(self.nodes); nodes[node]=newp
        dL=0.0; newcells={}
        for i in incident:
            a,b=self.edges[i]
            dL+=float(np.hypot(*(nodes[a]-nodes[b])))-float(np.hypot(*(self.nodes[a]-self.nodes[b])))
            cells=self.seg_cells(nodes[a],nodes[b]); newcells[i]=cells
        obj,det,cut=self.eval_state(nodes,self.edges,self.length+dL,
            self.people_delta([self.edge_cells[i] for i in incident],list(newcells.values())))
        return obj,("move",node,newp,newcells,dL)
    def apply_move(self,node,newp,newcells,dL):
        self.nodes[node]=newp; self.length+=dL
        for i,cells in newcells.items():
            self.cover_count[list(self.edge_cells[i])]-=1; self.cover_count[list(cells)]+=1; self.edge_cells[i]=cells
    def try_insert(self,point,neighbors):
        nodes=self.nodes+[point]; nid=len(self.nodes)
        edges=self.edges+[(nid,b) for b in neighbors]
        dL=0.0; cells_list=[]
        for b in neighbors:
            dL+=float(np.hypot(*(point-self.nodes[b])))
            cells=self.seg_cells(point,self.nodes[b]); cells_list.append(cells)
        obj,det,cut=self.eval_state(nodes,edges,self.length+dL,self.people_delta([],cells_list))
        return obj,("insert",point,tuple(neighbors),cells_list,dL)
    def apply_insert(self,point,neighbors,cells_list,dL):
        nid=len(self.nodes); self.nodes.append(point); self.length+=dL
        for b,cells in zip(neighbors,cells_list):
            self.cover_count[list(cells)]+=1
            self.edges.append((nid,b)); self.edge_cells.append(cells)
    def try_shortcut(self,node):
        incident=[i for i,(a,b) in enumerate(self.edges) if a==node or b==node]
        if len(incident)<2 or len(incident)>4: return None
        nbrs=[b if a==node else a for a,b in (self.edges[i] for i in incident)]
        # reconnect neighbors by MST (Prim)
        rest=set(nbrs[1:]); tree=[nbrs[0]]; new_edges=[]
        while rest:
            best=min(((float(np.hypot(*(self.nodes[u]-self.nodes[v]))),u,v) for u in tree for v in rest))
            new_edges.append((best[1],best[2])); tree.append(best[2]); rest.remove(best[2])
        dL=0.0
        for i in incident:
            a,b=self.edges[i]; dL-=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
        cells_list=[]
        for a,b in new_edges:
            dL+=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
            cells=self.seg_cells(self.nodes[a],self.nodes[b]); cells_list.append(cells)
        edges=[e for i,e in enumerate(self.edges) if i not in set(incident)]+new_edges
        obj,det,cut=self.eval_state(self.nodes,edges,self.length+dL,
            self.people_delta([self.edge_cells[i] for i in incident],cells_list))
        return obj,("shortcut",node,tuple(incident),tuple(new_edges),cells_list,dL)
    def apply_shortcut(self,node,incident,new_edges,cells_list,dL):
        self.length+=dL
        for i in incident: self.cover_count[list(self.edge_cells[i])]-=1
        keep=[i for i in range(len(self.edges)) if i not in set(incident)]
        self.edges=[self.edges[i] for i in keep]; self.edge_cells=[self.edge_cells[i] for i in keep]
        for (a,b),cells in zip(new_edges,cells_list):
            self.cover_count[list(cells)]+=1; self.edges.append((a,b)); self.edge_cells.append(cells)
    def candidates(self):
        cur,det,cut=self.current()
        self._cur_det,self._cur_cut=det,cut
        self.approx=True
        results=[]
        # removals
        for i in range(len(self.edges)):
            results.append(self.try_remove(i))
        # additions: kNN pairs
        nodes=np.array(self.nodes); tree=cKDTree(nodes)
        existing={tuple(sorted(e)) for e in self.edges}
        pairs=set()
        for a in range(len(nodes)):
            dd,kk=tree.query(nodes[a],k=min(8,len(nodes)))
            for b in np.atleast_1d(kk):
                b=int(b)
                if b!=a and tuple(sorted((a,b))) not in existing: pairs.add(tuple(sorted((a,b))))
        for a,b in pairs:
            if np.hypot(*(nodes[a]-nodes[b]))<=10:
                results.append(self.try_add(a,b))
        # bends toward uncovered pop near edge + perpendicular offsets
        uncovered=self.cover_count==0
        for i,(a,b) in enumerate(self.edges):
            pa,pb=self.nodes[a],self.nodes[b]; mid=(pa+pb)/2; L=float(np.hypot(*(pb-pa)))
            if L<3.0: continue
            direction=(pb-pa)/L; perp=np.array([-direction[1],direction[0]])
            cand_pts=[]
            # uncovered cells within 3km of midpoint
            idx=self.cell_tree.query_ball_point(mid,3.0)
            idx=[j for j in idx if uncovered[j]]
            if idx:
                w=self.X[idx,2]; cen=(self.X[idx,:2]*w[:,None]).sum(0)/w.sum()
                # project cen onto perpendicular through mid, clamp offset
                off=float(np.dot(cen-mid,perp)); off=max(-2.5,min(2.5,off))
                if abs(off)>0.3: cand_pts.append(mid+perp*off)
                cand_pts.append(np.clip(cen,-30,30))
            if not cand_pts:
                cand_pts.append(mid+perp*1.2); cand_pts.append(mid-perp*1.2)
            for p in cand_pts:
                if np.max(np.abs(p))<=30:
                    results.append(self.try_bend(i,np.array(p,float)))
        # move Steiner nodes
        for node in range(len(self.P),len(self.nodes)):
            incident=[b if a==node else a for a,b in self.edges if a==node or b==node]
            if not incident: continue
            cen=np.mean([self.nodes[j] for j in incident],axis=0)
            for p in [cen, (self.nodes[node]+cen)/2]:
                if np.hypot(*(p-self.nodes[node]))>0.2:
                    results.append(self.try_move(node,np.array(p,float)))
        # insert nodes at uncovered dense clusters
        unc=np.where(uncovered)[0]
        if len(unc):
            order=unc[np.argsort(-self.X[unc,2])]
            chosen_pts=[]
            for j in order[:400]:
                p=self.X[j,:2]
                if any(np.hypot(*(p-q))<3.0 for q in chosen_pts): continue
                idx=self.cell_tree.query_ball_point(p,1.5)
                idx=[q for q in idx if uncovered[q]]
                if not idx: continue
                w=self.X[idx,2]; cen=(self.X[idx,:2]*w[:,None]).sum(0)/w.sum()
                chosen_pts.append(cen)
                dd,kk=tree.query(cen,k=min(4,len(nodes)))
                kk=[int(x) for x in np.atleast_1d(kk)]
                for nb in [kk[:1],kk[:2],kk[:3]]:
                    results.append(self.try_insert(np.array(cen,float),nb))
                if len(chosen_pts)>=8: break
        # shortcut Steiner nodes
        for node in range(len(self.P),len(self.nodes)):
            r=self.try_shortcut(node)
            if r: results.append(r)
        results.sort(key=lambda r:r[0])
        # exact-evaluate top candidates, diverse by type
        self.approx=False
        exact=[]; quota={"remove":25,"add":25,"bend":15,"move":8,"insert":10,"shortcut":10}
        seen={}
        for _,move in results:
            kind=move[0]
            if seen.get(kind,0)>=quota.get(kind,10): continue
            seen[kind]=seen.get(kind,0)+1
            if kind=="remove": exact.append(self.try_remove(move[1]))
            elif kind=="add": exact.append(self.try_add(move[1],move[2]))
            elif kind=="bend": exact.append(self.try_bend(move[1],move[2]))
            elif kind=="move": exact.append(self.try_move(move[1],move[2]))
            elif kind=="insert": exact.append(self.try_insert(move[1],list(move[2])))
            elif kind=="shortcut":
                r=self.try_shortcut(move[1])
                if r: exact.append(r)
        exact.sort(key=lambda r:r[0])
        return cur,exact
    def clean(self):
        adj={}
        for a,b in self.edges:
            adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        seen={0}; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if v not in seen: seen.add(v); stack.append(v)
        keep=[i for i,(a,b) in enumerate(self.edges) if a in seen and b in seen]
        if len(keep)<len(self.edges):
            for i in range(len(self.edges)):
                if i not in set(keep):
                    a,b=self.edges[i]
                    self.length-=float(np.hypot(*(self.nodes[a]-self.nodes[b])))
                    self.cover_count[list(self.edge_cells[i])]-=1
            self.edges=[self.edges[i] for i in keep]; self.edge_cells=[self.edge_cells[i] for i in keep]
            self._people_cur=None
    def run(self,rounds=60,verbose=False):
        self.clean()
        for r in range(rounds):
            self.clean()
            cur,results=self.candidates()
            if not results or results[0][0]>=cur-0.02:
                if verbose: print(" stop round",r,"obj",round(cur,1))
                break
            obj,move=results[0]
            if verbose: print(f" round{r} obj {cur:.1f}->{obj:.1f} {move[0]} len={self.length:.0f} people={self.people():.3f}")
            kind=move[0]
            self._people_cur=None
            if kind=="remove": self.apply_remove(move[1])
            elif kind=="add": self.apply_add(move[1],move[2],move[3])
            elif kind=="bend": self.apply_bend(move[1],move[2],move[3],move[4])
            elif kind=="move": self.apply_move(move[1],move[2],move[3],move[4])
            elif kind=="insert": self.apply_insert(move[1],list(move[2]),move[3],move[4])
            elif kind=="shortcut": self.apply_shortcut(move[1],move[2],move[3],move[4],move[5])
        return self.net()
    def net(self):
        return {"nodes":[list(map(float,p)) for p in self.nodes],
                "links":[list(e) for e in self.edges],"peaks":list(range(len(self.P)))}

def adaptive_targets(city):
    X=np.array(city["people"],float)
    def spacing(v):
        u=np.unique(np.round(v,3)); d=np.diff(u); d=d[d>0.05]
        return float(np.median(d)) if len(d) else 1.0
    cell=spacing(X[:,0])*spacing(X[:,1])
    tot=X[:,2].sum(); pop_m=tot/1e6
    s=np.sort(X[:,2])[::-1]; cum=np.cumsum(s)/tot
    n80=int(np.searchsorted(cum,0.8)); dens80=0.8*tot/max(n80*cell,1)/1000.0
    r=np.hypot(X[:,0],X[:,1]); wr=float((r*X[:,2]).sum()/tot)
    lp=math.log2(max(pop_m,0.5)/4.0); ld=math.log2(max(dens80,0.5)/6.0)
    pt=0.70+0.045*lp+0.055*ld+0.012*(13-wr)
    if wr<11: pt+=0.02*(11-wr)
    pt=float(np.clip(pt,0.60,0.79))
    dt=float(np.clip(1.44-0.03*lp-0.02*ld,1.33,1.50))
    cut=float(np.clip(16-6*lp-4*ld,9,30))
    return pt,dt,cut,{"pop_m":round(pop_m,2),"dens80":round(dens80,1),"wr":round(wr,1)}

def gabriel_edges(P):
    D=cdist(P,P); tri=Delaunay(P); es=set()
    for t in tri.simplices:
        for a,b in [(t[0],t[1]),(t[1],t[2]),(t[2],t[0])]: es.add((min(a,b),max(a,b)))
    gab=[]
    for a,b in es:
        mid=(P[a]+P[b])/2; rad=D[a,b]/2
        if np.all(np.hypot(P[:,0]-mid[0],P[:,1]-mid[1])>=rad-1e-9): gab.append((a,b))
    return gab

def solve(city, pt, dt, cut_budget, starts=("hybrid","del90"), rounds=120, verbose=False):
    best=None
    for start in starts:
        if start=="hybrid":
            net,cov,nl=build_line_net(city,pt+0.04)
            edges={tuple(sorted(e)) for e in net["links"]}|set(gabriel_edges(np.array(city["peaks"],float)))
            net["links"]=[list(e) for e in sorted(edges)]
        elif start=="del90":
            net,rem=delaunay_build(city,total=90,sep=2.5,people_target=pt,detour_target=dt,cut_km_budget=cut_budget)
        elif start=="del70":
            net,rem=delaunay_build(city,total=70,sep=3.0,people_target=pt,detour_target=dt,cut_km_budget=cut_budget)
        elif start=="del60":
            net,rem=delaunay_build(city,total=60,sep=3.5,people_target=pt,detour_target=dt,cut_km_budget=cut_budget)
        else:
            raise ValueError(start)
        opt=Opt(city,net,pt,dt,cut_budget)
        net2=opt.run(rounds=rounds)
        obj,det,cut=opt.current()
        if verbose:
            print(f"  start={start} obj={obj:.0f} len={opt.length:.0f} people={opt.people():.3f} det={det:.3f} cutkm={cut:.0f}",flush=True)
        if best is None or obj<best[0]:
            best=(obj,net2,start)
    return best



def main():
    with open(sys.argv[1]) as f:
        city=json.load(f)
    pt,dt,cut,feat=adaptive_targets(city)
    try:
        obj,net,start=solve(city,pt,dt,cut,starts=("hybrid","del90"),rounds=120)
    except Exception:
        # Fallback: Gabriel graph of the peaks (always connected, direct).
        P=np.array(city["peaks"],float)
        net={"nodes":P.tolist(),"links":[list(e) for e in gabriel_edges(P)],
             "peaks":list(range(len(P)))}
    # Final sanity: peaks exactly in place, coordinates inside the box,
    # no duplicate or self links.
    nodes=[list(map(float,p)) for p in net["nodes"]]
    for i,p in enumerate(city["peaks"]):
        nodes[i]=[float(p[0]),float(p[1])]
    nodes=[[max(-30.0,min(30.0,x)),max(-30.0,min(30.0,y))] for x,y in nodes]
    seen=set(); links=[]
    for a,b in net["links"]:
        a,b=int(a),int(b)
        if a==b: continue
        key=(min(a,b),max(a,b))
        if key in seen: continue
        seen.add(key); links.append([a,b])
    out={"nodes":nodes,"links":links,"peaks":list(range(len(city["peaks"])))}
    with open(sys.argv[2],"w") as f:
        json.dump(out,f)

if __name__=="__main__":
    main()
