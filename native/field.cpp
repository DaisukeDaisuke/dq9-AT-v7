// Conditional field engine. All game assets and RNG state are caller data.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dq {
using I=int32_t;
using U=uint64_t;
struct Vec {
    I x{}, h{}, z{};
    bool operator==(const Vec&) const = default;
    Vec operator-(Vec b) const {return {x-b.x,h-b.h,z-b.z};}
};
constexpr I Q=4096, Pi=0x3244,Tau=0x6488;
int64_t dot(Vec a,Vec b){return int64_t(a.x)*b.x+int64_t(a.h)*b.h+int64_t(a.z)*b.z;}
U sqrt_i(U n){
    U u=static_cast<U>(std::sqrt(static_cast<double>(n)));
    while ((u+1)<=n/(u+1)) ++u;
    while(u && u>n/u) --u;
    return u;
}
I mul(int64_t a,int64_t b){return (a*b+2048)>>12;}
I divq(I a,I b){return (((int64_t(a)<<32)/b)+(1<<19))>>20;}
I dist(Vec a,Vec b){
    Vec v=a-b;return (sqrt_i(dot(v,v)*4)+1)>>1;
}
Vec norm(Vec v){
    U sq=dot(v,v);if(!sq)return v;
    int64_t q=((U(1)<<56)/sq)*sqrt_i(sq*4);
    auto at=[q](I x){return I((q*x+(int64_t(1)<<44))>>45);};
    return {at(v.x),at(v.h),at(v.z)};
}
Vec advance(Vec p,Vec axis,I length){
    return {p.x+mul(axis.x,length),p.h+mul(axis.h,length),p.z+mul(axis.z,length)};
}
I mod(I a,I n){I r=a%n;return r<0?r+n:r;}
I diff(I a,I b){
    I d=mod(b-a+Pi,Tau)-Pi;return d==-Pi && b>a?Pi:d;
}
std::optional<Vec> corrected(Vec p,Vec home,Vec node){
    I d=dist(p,node),len=dist(home,node);
    if(d<=10*Q||!len)return node;
    Vec u=advance({},home-node,divq(Q,len)),v=advance({},p-node,divq(Q,d));
    I cos=(dot(u,v)+2048)>>12;if(cos<=0)return {};
    I along=mul(d,cos);
    Vec near=along>len?home:advance(node,u,along);
    I r=dist(p,near);if(r>=10*Q)return {};
    if(!r)return node;
    I sq=std::max(0,Q-divq(mul(r,r),100*Q));
    I span=10*((sqrt_i(U(sq)<<32)+512)>>10);
    if(span<=5*Q)return node;
    return advance(near,norm(node-near),std::min(span,dist(node,near)));
}
I separ(Vec a,Vec b){
    Vec d=a-b;
    return std::max({std::abs(d.x),std::abs(d.h),std::abs(d.z)});
}
struct Node {Vec p; I attr, flags, begin, end;};
struct Group {I id, tod, attr, delay;};
// ROM caps local choices at 16 node entries / 6 encounter groups.
template<class T,size_t N> struct Bounded {
    T item[N];
    I n=0;
    I size()const{return n;}
    bool empty()const{return !n;}
    T* begin(){return item;}
    T* end(){return item+n;}
    const T* begin()const{return item;}
    const T* end()const{return item+n;}
    const T& operator[](I i)const{return item[i];}
    T& operator[](I i){return item[i];}
    void push_back(T a){if(n==I(N))throw std::length_error("ROM table limit");item[n++]=a;}
};
struct Rule {I level,mode,low;};
struct Region {double x0,x1,z0,z1;};
struct Box {I begin,end, region_begin,region_end;};
struct Frame {I begin,end;};
struct Step {Vec p;I yaw,truth,eff,ticks,extra,begin,end,home,party_begin,party_end;};
struct MaskDef {I group,species,level,mode,low;};
struct Actor {
    Vec pos, birth_pos, goal;
    I slot, node, birth_node, group, draw, born;
    I yaw, aim, state, previous, entered, detect, blocked, ready, speed;
    bool operator==(const Actor&) const = default;
};
static_assert(sizeof(Actor)==24*sizeof(I));
struct Cohort {
    std::array<Actor,12> data{};
    I n{};
    auto begin(){return data.begin();}
    auto end(){return data.begin()+n;}
    auto begin()const{return data.begin();}
    auto end()const{return data.begin()+n;}
    size_t size()const{return n;}
    Actor& operator[](size_t i){return data[i];}
    const Actor& operator[](size_t i)const{return data[i];}
    void push_back(Actor a){data[n++]=a;}
    void pop_back(){--n;}
    void insert(Actor* pos,Actor a){
        if(n>=12)throw std::range_error("full cohort");
        for(auto* endp=end();endp!=pos;--endp)*endp=*(endp-1);
        *pos=a;++n;
    }
    bool operator==(const Cohort& b)const{
        if(n!=b.n)return false;
        for(I j=0;j<n;++j)if(!(data[j]==b.data[j]))return false;
        return true;
    }
};
struct Key {
    I wait,y;
    Cohort actors;
    bool operator==(const Key&) const = default;
};
size_t mix(size_t h,I x){return (h^uint32_t(x))*1099511628211ull;}
struct Hash {
    size_t operator()(const Key& k)const {
        size_t h=mix(k.wait,k.y);
        for(const auto& a:k.actors){
            for(I x:{a.pos.x,a.pos.h,a.pos.z,a.birth_node,a.birth_pos.x,a.birth_pos.h,a.birth_pos.z,
                     a.goal.x,a.goal.h,a.goal.z,a.slot,a.node,a.group,a.draw,a.born,a.yaw,a.aim,
                     a.state,a.previous,a.entered,a.detect,a.blocked,a.ready,a.speed})
                h=mix(h,x);
        }
        return h;
    }
};
struct Bits {
    // Entire entry AT cohort. Empty high or low words are not allocated.
    size_t start{};
    std::vector<U> data;
    Bits()=default;
    Bits(const U* words,size_t size):data(words,words+size){trim();}
    void trim(){
        size_t lo=0,hi=data.size();while(hi && !data[hi-1])--hi;
        while(lo<hi && !data[lo])++lo;
        if(!hi){data.clear();start=0;return;}
        data.resize(hi);
        if(lo){data.erase(data.begin(),data.begin()+lo);start+=lo;}
    }
    explicit operator bool()const{return !data.empty();}
    void combine(const Bits& b){
        if(!b)return;
        if(!*this){*this=b;return;}
        if(b.start<start){
            data.insert(data.begin(),start-b.start,0);
            start=b.start;
        }
        size_t offset=b.start-start;
        if(offset+b.data.size()>data.size())data.resize(offset+b.data.size());
        for(size_t i=0;i<b.data.size();++i)data[offset+i]|=b.data[i];
    }
    Bits guard(const std::vector<U>& mask,I shift) const {
        Bits b;
        b.start=start;b.data.resize(data.size());
        for(size_t i=0;i<data.size();++i){
            size_t where=start+i+shift/64;
            U m=where<mask.size()?mask[where]>>(shift%64):0;
            if(shift%64 && where+1<mask.size())m|=mask[where+1]<<(64-shift%64);
            b.data[i]=data[i]&m;
        }
        b.trim();
        return b;
    }
};
using Front=std::unordered_map<Key,Bits,Hash>;
using Hit=std::tuple<Actor,I,Bits>;
struct Native {
    std::vector<Node> nodes;
    std::vector<I> edges, sine, atan;
    std::vector<Group> groups;
    std::map<std::pair<I,I>,std::vector<U>> species;
    std::map<I,std::vector<std::pair<Rule,std::vector<U>>>> behavior;
    std::map<std::tuple<I,I,I>,std::vector<U>> masks;
    std::vector<uint16_t> raw;
    using Face=std::array<Vec,3>;
    std::map<std::pair<I,I>,std::vector<Face>> surfaces;
    I words{},near{};
    const Box* boxes{};
    const Frame* frames{};
    const Vec* party{};
    const Region* regions{};
    const I* ids{};
    I tod{},ticks{},now{},clock{};
    Vec p{};
    I work{},peak{};
    inline std::pair<I,I> trig(I angle)const {
        I i=2*(mod(angle,Tau)*Q/Tau);
        return {sine[i],sine[i+1]};
    }
    I bearing(Vec from,Vec to)const{
        Vec n=norm(to-from);
        I x=std::abs(n.x),z=std::abs(n.z);
        if(!x&&!z)return 0;
        I a=x==z?3217:x<z?atan[std::min(128,divq(x,z)>>5)]:
                            6434-atan[std::min(128,divq(z,x)>>5)];
        if(n.z<0)a=Pi-a;
        if(n.x<0)a=-a;
        return mod(a,Tau);
    }
    std::vector<U>& rngmask(I kind,I n,I i){
        auto key=std::make_tuple(kind,n,i);
        auto [it,created]=masks.try_emplace(key);
        auto& m=it->second;if(!created)return m;
        m.resize(words,0);
        for(size_t j=0;j<raw.size();++j){
            I value=kind?I(n*((double(raw[j])-1)/32767.0)):raw[j]%n;
            if(value==i)m[j/64]|=U(1)<<(j%64);
        }
        return m;
    }
    I home() const {
        // 02028524 route for player. Equal Manhattan scores keep ROM order.
        Vec rounded={(p.x>>12)*Q,(p.h>>12)*Q,(p.z>>12)*Q};
        I best=0;int64_t score=INT64_MAX;
        for(I j=0;j<I(nodes.size());++j){
            Vec d=nodes[j].p-rounded;
            int64_t s=int64_t(std::abs(d.x))+std::abs(d.h)+std::abs(d.z);
            if(s<score){best=j;score=s;}
        }
        return best;
    }
    Bounded<I,6> groups_for(I a)const{
        Bounded<I,6> all,out;
        for(I i=0;i<I(groups.size());++i){
            const auto& g=groups[i];
            if((g.tod==0 && !tod)||(g.tod==1 && tod))continue;
            all.push_back(i);
            if(!g.attr || (g.attr&a))out.push_back(i);
        }
        return out.empty()?all:out;
    }
    static bool occupied(const Cohort& actors,I i) {
        return std::any_of(actors.begin(),actors.end(),[i](const Actor& a){return a.node==i;});
    }
    static void add(Front& f, Key k, Bits b){
        if(!b)return;
        auto [it,created]=f.try_emplace(std::move(k),std::move(b));
        if(!created)it->second.combine(b);
    }
    template<class Call>
    void generate(Key key,const Bits& bits,const Step& step,Call&& yield){
        const I n=I(key.actors.size());
        int crowd=0;
        for(const auto& a:key.actors){
            Vec d=a.pos-p;
            if(std::abs(d.x)<=15*Q && std::abs(d.z)<=15*Q && d.h>=-Q/2 && d.h<=3*Q/2)
                ++crowd;
        }
        if(key.wait<1000 || n>=12 || crowd>=3){
            yield(key,bits);return;
        }
        I held=step.home<0?home():step.home;auto h=nodes[held];
        Bounded<I,16> free;
        for(I j=h.begin;j<h.end;++j)if(!occupied(key.actors,edges[j]))free.push_back(edges[j]);
        if(h.begin!=h.end && dist(h.p,p)>5*Q && !occupied(key.actors,held) &&
           std::find(free.begin(),free.end(),held)==free.end())free.push_back(held);
        if(free.empty()){yield(key,bits);return;}
        I high=0,winner=-1;
        auto [si,co]=trig(step.yaw);
        for(I j:free){
            I s=(dot({si,0,co},norm(nodes[j].p-p))+2048)>>12;
            if(s>high){high=s;winner=j;}
        }
        bool fallback=winner<0;
        if(!fallback){free[0]=winner;free.n=1;}
        key.y+=fallback;
        for(I i=0;i<I(free.size());++i){
            Bits part=fallback?bits.guard(rngmask(0,free.size(),i),key.y):bits;
            if(!part)continue;
            I j=free[i];
            const auto& node=nodes[j];
            auto dest=corrected(p,h.p,node.p);
            bool overlap=false;
            if(dest){
                for(const auto& a:key.actors){
                    Vec d=*dest-a.pos;
                    if(std::abs(d.x)<=3*Q && std::abs(d.h)<=5*Q && std::abs(d.z)<=3*Q)
                        overlap=true;
                }
            }
            bool near_party=dest && dist(*dest,p)<14336;
            for(I t=step.party_begin;dest && !near_party && t<step.party_end;++t)
                near_party=dist(*dest,party[t])<14336;
            if((node.flags&2) || !dest || near_party || overlap){
                yield(key,part);continue;
            }
            auto allowed=groups_for(node.attr);
            if(allowed.empty())yield(key,part);
            for(I k=0;k<I(allowed.size());++k){
                const auto& g=groups[allowed[k]];
                Bits candidate=part.guard(rngmask(1,allowed.size(),k),key.y+1);
                if(!candidate)continue;
                Key b=key;
                ++b.y;
                if(key.wait>=g.delay*1000){
                    ++b.y;b.wait=0;
                    Actor a{};
                    a.pos=a.birth_pos=*dest;
                    if(!surfaces.empty())a.pos.h=height(a.pos);
                    a.birth_node=a.node=j;
                    a.group=g.id; a.draw=b.y;a.born=clock;
                    a.entered=now-step.eff;a.previous=-1;
                    a.yaw=a.aim=bearing(a.birth_pos,p);
                    I slot=0;
                    auto pos=b.actors.begin();
                    while(pos!=b.actors.end() && pos->slot==slot){++pos;++slot;}
                    a.slot=slot;
                    b.actors.insert(pos,a);
                }
                yield(std::move(b),candidate);
            }
        }
    }
    static Actor idle(Actor a,I t,bool blocked=false){
        a.previous=a.state;a.state=1;a.entered=t;a.detect=t;a.speed=0;
        a.blocked=blocked;a.goal={};
        return a;
    }
    void add_face(Face face){
        I x0=std::min({face[0].x,face[1].x,face[2].x})>>14;
        I x1=std::max({face[0].x,face[1].x,face[2].x})>>14;
        I z0=std::min({face[0].z,face[1].z,face[2].z})>>14;
        I z1=std::max({face[0].z,face[1].z,face[2].z})>>14;
        for(I x=x0;x<=x1;++x)for(I z=z0;z<=z1;++z)surfaces[{x,z}].push_back(face);
    }
    static int64_t cross(I a,I b,I c,I d){return int64_t(a)*d-int64_t(b)*c;}
    I height(Vec p)const {
        auto it=surfaces.find({p.x>>14,p.z>>14});
        if(it==surfaces.end())return p.h;
        I best=INT32_MIN;
        for(const auto& face:it->second){
            auto [a,b,c]=face;
            Vec u=b-a,v=c-a,d=p-a;
            int64_t det=cross(u.x,u.z,v.x,v.z);
            if(!det)continue;
            int64_t wb=cross(d.x,d.z,v.x,v.z),wc=cross(u.x,u.z,d.x,d.z);
            if(det<0){wb=-wb;wc=-wc;det=-det;}
            if(wb<0||wc<0||wb+wc>det)continue;
            int64_t share=u.h*wb+v.h*wc+det/2;
            I y=a.h+I(share/det)-(share<0 && share%det!=0)+0x199;
            if(p.h-10*Q<=y && y<=p.h+Q)best=std::max(y,best);
        }
        return best==INT32_MIN?p.h:best;
    }
    Actor move(Actor a)const {
        if(!a.speed && a.aim==a.yaw)return a;
        I lim=(a.state==4?151:808)*ticks;
        a.yaw=mod(a.yaw+std::clamp(diff(a.yaw,a.aim),-lim,lim),Tau);
        I len=mul(a.speed,Q-divq(std::abs(diff(a.yaw,a.aim)),Pi))*ticks;
        auto [s,c]=trig(a.yaw);
        a.pos=advance(a.pos,{s,0,c},len);
        if(a.speed && !surfaces.empty())a.pos.h=height(a.pos);
        return a;
    }
    bool discover(const Actor& a,I mode)const{
        if(!mode)return false;
        I r=mode==1||mode==3?14336:30720;
        I d=dist(a.pos,p);
        if(mode>=3)return d<r;
        if(d<=0||d>r)return false;
        auto [s,c]=trig(a.aim);
        return dot(p-a.pos,{s,0,c})>int64_t(0xb50)*d;
    }
    template<class Taken,class Call>
    void walk(Actor a,I level,const Taken& occupied,I y,const Bits& bits,Call&& yield){
        Bounded<I,16> targets;
        bool draw=false;
        if(a.previous>=4 && a.previous<=6){
            I best=-1,nearest=INT32_MAX;
            for(I j=0;j<I(nodes.size());++j){
                I d=dist(a.pos,nodes[j].p);
                if(d<nearest){best=j;nearest=d;}
            }
            targets.push_back(best);
        } else if(!a.ready){
            if(occupied(a.node)){yield(a,y,bits);return;}
            targets.push_back(a.node);
        } else {
            I attr=0;for(auto g:groups)if(g.id==a.group)attr=g.attr;
            const auto& node=nodes[a.node];
            for(I j=node.begin;j<node.end;++j){
                I i=edges[j];
                if(!occupied(i) && (!nodes[i].attr || (nodes[i].attr&attr)))targets.push_back(i);
            }
            if(targets.empty()){yield(a,y,bits);return;}
            draw=true;
        }
        for(I i=0;i<I(targets.size());++i) {
            Bits chosen=draw?bits.guard(rngmask(0,targets.size(),i),y+1):bits;
            if(!chosen)continue;
            Actor b=a;
            b.node=targets[i];b.ready=true;b.blocked=false;
            Vec target=nodes[b.node].p;
            if(dist(b.pos,target)>=Q){
                b.state=2;b.previous=1;b.entered=now;b.goal=target;
                b.aim=bearing(b.pos,target);
                b.speed=std::array<I,4>{0,154,230,450}[level];
            }
            yield(b,y+draw,chosen);
        }
    }
    template<class Taken,class Call>
    void update(Actor a,const Taken& occupied,I y,const Bits& bits,Call&& yield){
        a=move(a);
        I age=now-a.entered;
        if(a.state==0){yield(age>1000?idle(a,now):a,y,bits);return;}
        if(a.state==4 || a.state==5){
            I d=dist(a.pos,p);
            if((d>0 && d<near)||(a.state==4 && d>30720))a=idle(a,now,true);
            else if(a.state==4)a.aim=bearing(a.pos,p);
            else if(dist(a.pos,a.goal)<6144)a=idle(a,now);
            yield(a,y,bits);return;
        }
        bool notice=(a.state==1||a.state==2)&&now-a.detect>=2000&&!a.blocked;
        bool ready=a.state==1&&age>4000;
        if((a.state==1&&!ready&&(!notice||dist(a.pos,p)>30720))||(a.state==10&&age<=225)){
            yield(a,y,bits);return;
        }
        std::vector<Hit> out;
        auto add=[&](Actor b,I offset,const Bits& support){
            for(auto& [actor,d,bs]:out){
                if(actor==b && d==offset){bs.combine(support);return;}
            }
            out.emplace_back(b,offset,support);
        };
        for(const auto& pair:behavior.at(a.group)){
            const auto& [rule,mask]=pair;
            Bits ok=bits.guard(mask,a.draw);
            if(!ok)continue;
            auto b=a;
            if(notice&&discover(a,rule.mode)){
                b.state=10;b.previous=a.state;b.entered=now;b.speed=0;
                b.aim=bearing(a.pos,p);
            }else if(a.state==10){
                b.state=rule.low?4:5;b.previous=10;b.entered=now;b.speed=450;b.ready=true;
                b.aim=bearing(a.pos,p);
                b.goal=rule.low?Vec{}:advance(a.pos,norm(p-a.pos),10*Q);
            }else if(ready){
                walk(a,rule.level,occupied,y,ok,add);continue;
            }else if(a.state==2){
                Vec d=a.goal-a.pos;
                if(int64_t(d.x)*d.x+int64_t(d.z)*d.z<Q*Q){b=idle(a,now);b.detect=a.detect;}
                else b.aim=bearing(a.pos,a.goal);
            }
            add(b,y,ok);
        }
        for(const auto& [actor,d,bs]:out)yield(actor,d,bs);
    }
    void slots(Front& next,const Key& src,Key& dest,const Bits& bits,size_t index,const Step& step){
        if(index==src.actors.size()){
            Bits b=bits;
            for(I i=step.begin;i<step.end && b;++i){
                const auto& frame=frames[i];
                if(frame.end-frame.begin>I(dest.actors.size()))return;
                b=explain(dest.actors,b,frame.begin,frame.end,0);
            }
            add(next,dest,std::move(b));return;
        }
        auto occupied=[&](I j){
            if(Native::occupied(dest.actors,j))return true;
            auto it=src.actors.begin()+index+1;
            return std::any_of(it,src.actors.end(),[j](const Actor& a){return a.node==j;});
        };
        I previous=dest.y;
        update(src.actors[index],occupied,dest.y,bits,[&](Actor b,I y,const Bits& allowed){
            bool keep=separ(b.pos,p)<=25*Q || b.state==8 || b.state==9;
            for(I i=step.party_begin;!keep && i<step.party_end;++i)
                keep=separ(b.pos,party[i])<=25*Q;
            if(keep)dest.actors.push_back(b);
            dest.y=y;
            slots(next,src,dest,allowed,index+1,step);
            if(keep)dest.actors.pop_back();
        });
        dest.y=previous;
    }
    Bits explain(const Cohort& cohort,const Bits& support,I i,I end,I taken){
        if(i==end)return support;
        Bits out;
        const Box& box=boxes[i];
        for(I j=0;j<I(cohort.size());++j) {
            if(taken&(1<<j))continue;
            const Actor& a=cohort[j];
            bool fits=box.region_begin==box.region_end;
            double x=a.pos.x/double(Q),z=a.pos.z/double(Q);
            for(I r=box.region_begin;r<box.region_end && !fits;++r){
                const auto& q=regions[r];
                fits=q.x0<=x && x<=q.x1 && q.z0<=z && z<=q.z1;
            }
            if(!fits)continue;
            Bits b;
            for(I n=box.begin;n<box.end;++n){
                if(auto it=species.find({a.group,ids[n]});it!=species.end())
                    b.combine(support.guard(it->second,a.draw));
            }
            if(b)out.combine(explain(cohort,b,i+1,end,taken|(1<<j)));
        }
        return out;
    }
    Front solve(const Step* st,I n,const U* entries,I entry_words){
        Front live;
        add(live,{0,0,{}},Bits(entries,entry_words));
        now=clock=work=peak=0;
        for(I i=0;i<n && !live.empty();++i){
            const Step& u=st[i];
            p=u.p;ticks=u.ticks;now+=u.eff;clock+=u.truth;
            work+=live.size();peak=std::max(peak,I(live.size()));
            Front next;
            for(const auto& [key,bits]:live){
                Key prior=key;prior.wait+=u.truth;
                generate(std::move(prior),bits,u,[&](Key k,const Bits& b){
                    k.y+=u.extra;
                    if(k.y+12>=I(raw.size())-entry_words*64)
                        throw std::range_error("draw tape too short");
                    Key empty{k.wait,k.y,{}};
                    slots(next,k,empty,b,0,u);
                });
            }
            live.swap(next);
        }
        return live;
    }
};
}

using namespace dq;
extern "C" {
I v7_abi() noexcept {return 4;}
void* v7_field(const Node* nodes,I nn,const I* adj,I na,const Group* groups,I ng,
                const I* sine,const I* atan,const uint16_t* raw,I nr,
                const MaskDef* defs,I nd,const U* masks,I near,const Vec* faces,I nf) noexcept {
    try {
        auto* f=new Native;
        try{
            f->nodes.assign(nodes,nodes+nn);f->edges.assign(adj,adj+na);f->groups.assign(groups,groups+ng);
            f->sine.assign(sine,sine+8192);f->atan.assign(atan,atan+129);f->raw.assign(raw,raw+nr);
            f->near=near;f->words=(nr+63)/64;
            for(I i=0;i<nf;++i)f->add_face({faces[3*i],faces[3*i+1],faces[3*i+2]});
            for(I i=0;i<nd;++i){
                const MaskDef& m=defs[i];
                const U* at=masks+size_t(i)*f->words;
                std::vector<U> b(at,at+f->words);
                if(m.species>=0)f->species.emplace(std::make_pair(m.group,m.species),std::move(b));
                else f->behavior[m.group].push_back({{m.level,m.mode,m.low},std::move(b)});
            }
        }catch(...){delete f;throw;}
        return f;
    }catch(...){return nullptr;}
}
void v7_release(void* f) noexcept {delete static_cast<Native*>(f);}
using Callback=void(*)(I,I,const Actor*,I,const U*,I,I);
I v7_solve(void* f,const Step* steps,I n,I tod,const Frame* frames,
           const Box* boxes,const Region* regions,const I* ids,const Vec* party,const U* entry,
           I ew,Callback emit,I* stats) noexcept {
    try{
        Native& state=*static_cast<Native*>(f);
        state.tod=tod;state.frames=frames;state.boxes=boxes;state.regions=regions;state.ids=ids;state.party=party;
        for(const auto& [k,b]:state.solve(steps,n,entry,ew))
            emit(k.wait,k.y,k.actors.begin(),k.actors.size(),b.data.data(),b.start,b.data.size());
        stats[0]=state.work;stats[1]=state.peak;
        return 0;
    }catch(...){return -1;}
}
}
