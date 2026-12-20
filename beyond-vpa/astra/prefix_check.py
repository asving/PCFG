"""Finite tests of the prefix-automaton construction. No derivation length cap."""
from itertools import product
import numpy as np


def mass(grammar,root,prefix,exact=False,tol=2e-14):
    # States 0..n are matched prefix lengths, n+1 is the absorbing failure state.
    n=len(prefix)
    eye=np.eye(n+2)
    M={a:np.zeros_like(eye) for a in grammar}
    for rules in grammar.values():
        for _,rhs in rules:
            for a in rhs:
                if a not in M:
                    M[a]=eye[[i+1 if prefix[i]==a else n+1 for i in range(n)]
                             +[n+1 if exact else n,n+1]]
    for it in range(1,10000):
        new={}
        for A,rules in grammar.items():
            value=np.zeros_like(eye)
            for p,rhs in rules:
                term=eye
                for a in rhs:
                    term=term@M[a]
                value+=p*term
            new[A]=value
        M.update(new)
        # In a terminating grammar all rows sum to one in the limit.
        missing=1-M[root][0].sum()
        if missing<tol:
            return M[root][0,n],it
    raise RuntimeError('No tail certificate at the requested tolerance')


def check(grammar,alphabet,cases,reference):
    errors=[]
    for h in cases:
        den,_=mass(grammar,'S',h)
        pred=np.array([mass(grammar,'S',h+a)[0] for a in alphabet]+[mass(grammar,'S',h,True)[0]])/den
        errors.append(max(abs(pred-reference(h))))
        assert abs(pred.sum()-1)<1e-8
    print(len(errors),'positive prefixes, max error',max(errors))
    assert max(errors)<1e-8


if __name__=='__main__':
    # F(z)=.25 F(z)^2 + .1 + .65 z. Conditional on length, letters iid.
    grammar={'S':[(.25,'SS'),(.1,''),(.4,'a'),(.25,'b')]}
    c=[2*(1-np.sqrt(.9))]
    for n in range(1,6):
        c.append(((.65 if n==1 else 0)+.25*sum(c[i]*c[n-i] for i in range(1,n)))/(1-.5*c[0]))
    def independent(h):
        end=c[len(h)]/(1-sum(c[:len(h)]))
        return np.array([.4/.65*(1-end),.25/.65*(1-end),end])
    def strings(alphabet):
        return [''.join(s) for n in range(6) for s in product(alphabet,repeat=n)]
    check(grammar,'ab',strings('ab'),independent)
    def brackets(h):
        return np.array([.36,.64,0]) if h.count('(')>h.count(')') else np.array([.36,0,.64])
    cases=[h for h in strings('()') if all(h[:i].count('(')>=h[:i].count(')') for i in range(1,len(h)+1))]
    check({'S':[(.36,'(S)S'),(.64,'')]},'()',cases,brackets)
    check({'S':[(.3,'S'),(.7,'A')],'A':[(.6,'a'),(.4,'')]},'a',['','a'],
          lambda h: np.array([0,1] if h else [.6,.4]))
