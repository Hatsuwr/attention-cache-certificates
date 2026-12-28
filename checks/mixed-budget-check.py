"""Exact rational check of the synthetic mixed-grid counterexample."""
from fractions import Fraction as F
from struct import unpack
from math import factorial
if not __debug__: raise RuntimeError("enable assertions")
def binary32(word):
    return F(unpack(">f",bytes.fromhex(word))[0])
def bracket_exp(x,n=24):
    assert 0<=x<n+2
    l=sum((x**k/factorial(k) for k in range(n+1)),F(0))
    u=l+x**(n+1)/factorial(n+1)/(1-x/F(n+2))
    return l,u
k= binary32("3dad12dd")
kp=binary32("391e17ce")
endp=binary32("411e1730")
v=binary32("3f7f7f7f")
vp=binary32("3f7efeff")
v2=binary32("3a804020")
# decoded levels must be nearest exact binary32 words.
def f32_at_word(w): return F(unpack(">f",int(w).to_bytes(4,"big"))[0])
def nearest(word,value):
    w=int(word,16)
    assert abs(f32_at_word(w)-value) <= min(abs(f32_at_word(w-1)-value),abs(f32_at_word(w+1)-value))
nearest("391e17ce",endp/65535)
nearest("3f7efeff",F(254,255))
assert F(507,510)<v<F(509,510) and 0<v2<F(1,1022)
assert abs(v-vp)<=F(99,50000)
assert v2<=F(1,1000)
assert 13*kp/2<=F(98,100000)
# v>=v2, so true output monotone increasing in exp(s).
# decoded output increasing in exp(s), decreasing in exp(a).
sl,su=bracket_exp(13*k)
al,au=bracket_exp(13*kp)
lo=(sl*v+v2)/(sl+1)-su*vp/(su+al)
hi=(su*v+v2)/(su+1)-sl*vp/(sl+au)
assert lo>F(1,500)
assert lo>F("0.002081422329551")
assert hi<F("0.002081422329554")
print("exact interval: 0.002081422329551 < difference < 0.002081422329554")
