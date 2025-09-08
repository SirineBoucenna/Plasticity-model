#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 28 10:59:31 2024

@author: vasilis.dakos
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 28 09:02:42 2024

@author: vasilis.dakos
"""



import numpy as np
from scipy.integrate import odeint
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#Coefficients 

alpha=3
Tv0 =20
c= 0.01
c2=0.0001
Tm0=25 ## Old temperature
Tm2=25 # new Temperature
s0=0
beta=1
gamma = 2
b=500
b2=1000
P0=30  # old precipitation
P2=10  # new precipitation
m=0

Ns=500
S=np.linspace(0,1,Ns)
T = np.linspace(0,100,100)
X2=np.linspace(0.1,200,100)
Y2 = np.linspace(0.1,55,55)

def safe_exp(x):
    return np.exp(np.clip(x, -700, 700))  # Clip to avoid overflow


def Tm(t):
    return Tm0 + c * t

def V(t):
    return  c2 * t

def Tv(s):
    return Tv0 * np.sin(2 * np.pi * s + 5)

################################### original environmental conditions ########################3333333333###
def temp(s):
    return Tm0 + Tv(s) 


def der_temp(s) :
    res = 2*Tv0*np.pi *np.cos(2 * np.pi * s + 5)
    return res

def water(s, x):
    time_values = np.linspace(0, s, Ns) 
    integ = np.trapz(temp(time_values), time_values) 
    res =1/(1+safe_exp(b*((1 +alpha* x) *s + beta*integ - P0)) )
    return res 

def plast1(s,y): 
    res= 1/(1+safe_exp(b*(temp(s)-y)))
    return res

def plast(s,y) :
    time_values = np.linspace(0, s, Ns) 
    integ = np.trapz(plast1(time_values,y), time_values) 
    res = 2/(1+safe_exp(-b2*(integ-s)))
    return res


def rho(x1, x2,y1, y2):
    wtr1 = water(S,x1)
    wtr2=  water(S,x2)
    pls1 = plast(S,y1)
    pls2= plast(S,y2)
    vect = np.array(wtr1)* np.array(wtr2)* np.array(pls1)* np.array(pls2)
    res = np.mean(vect)
    return res

def a(x,y):
    pls =plast(S,y)
    wtr = []
    for i in range(len(S)) :
        wtr.append(water(S[i],x))
    vect = gamma * temp(S) *(1-np.array(wtr)) *pls 
    res = np.mean(vect) + m
    return res

def derx_a(x,y):
    wtr =water(S,x)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind =np.where(wtr<0.01)[0][0]
        sx = S[ind]
        res = plast(sx,y) * gamma * temp(sx) * alpha *sx / (1+ alpha*x +beta *temp(sx))
    else :
        res=0
    return res 


def dery_a(x,y):
    pls =plast(S,y)
    if len(np.where(pls<0.01)[0]) > 0:
        ind = np.where(pls<0.01)[0][0]
        sy = S[ind]
    else : 
        sy = 0
    res =  gamma * (1 - water(sy,x)) * temp(sy) / der_temp(sy)
    return res


def derx_rho(x1, x2,y1,y2):
    wtr =water(S,x1)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind =np.where(wtr<0.01)[0][0]
        sx1 = S[ind]
        res = (alpha *sx1) / (1+ alpha*x1 +beta *temp(sx1)) *water(sx1,x2)*plast(sx1,y1)*plast(sx1,y2)
    else :
        res= 0
    return res


def dery_rho(x1, x2,y1,y2):
    pls1 = plast(S,y1)
    if len(np.where(pls1<0.01)[0]) > 0 :
        ind1 = np.where(pls1<0.01)[0][0]
        sy1 = S[ind1]
        res = (water(sy1,x1) * water(sy1,x2) * plast(sy1,y2) ) / der_temp(sy1)
    else : 
        res =0
    return res



#####################################  new environmental conditions ############################################


def temp2(s):
    res=Tm2 + Tv(s) 
    return res


def water2(s, x):
    time_values = np.linspace(0, s, Ns) 
    integ = np.trapz(temp2(time_values), time_values) 
    res =1/(1+safe_exp(b*((1 +alpha* x) *s + beta*integ - P2)) )
    return res 

def plast12(s,y): 
    res= 1/(1+safe_exp(b*(temp2(s)-y)))
    return res

def plast2(s,y) :
    time_values = np.linspace(0, s, Ns) 
    integ = np.trapz(plast12(time_values,y), time_values) 
    res = 2/(1+safe_exp(-b2*(integ-s)))
    return res


def rho2(x1, x2,y1, y2):
    wtr1 = water2(S,x1)
    wtr2=  water2(S,x2)
    pls1 = plast2(S,y1)
    pls2= plast2(S,y2)
    vect = np.array(wtr1)* np.array(wtr2)* np.array(pls1)* np.array(pls2)
    res = np.mean(vect)
    return res

def a2(x,y):
    pls =plast2(S,y)
    wtr = []
    for i in range(len(S)) :
        wtr.append(water2(S[i],x))
    vect = gamma * temp2(S) *(1-np.array(wtr)) *pls 
    res = np.mean(vect) + m
    return res

def derx_a2(x,y):
    wtr =water2(S,x)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind =np.where(wtr<0.01)[0][0]
        sx = S[ind]
        res = plast2(sx,y) * gamma * temp2(sx) * alpha *sx / (1+ alpha*x +beta *temp2(sx))
    else :
        res=0
    return res 


def dery_a2(x,y):
    pls =plast2(S,y)
    if len(np.where(pls<0.01)[0]) > 0:
        ind = np.where(pls<0.01)[0][0]
        sy = S[ind]
    else : 
        sy = 0
    res =  gamma * (1 - water2(sy,x)) * temp2(sy) / der_temp(sy)
    return res


def derx_rho2(x1, x2,y1,y2):
    wtr =water2(S,x1)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind =np.where(wtr<0.01)[0][0]
        sx1 = S[ind]
        res = (alpha *sx1) / (1+ alpha*x1 +beta *temp2(sx1)) *water2(sx1,x2)*plast2(sx1,y1)*plast2(sx1,y2)
    else :
        res= 0
    return res


def dery_rho2(x1, x2,y1,y2):
    pls1 = plast2(S,y1)
    if len(np.where(pls1<0.01)[0]) > 0 :
        ind1 = np.where(pls1<0.01)[0][0]
        sy1 = S[ind1]
        res = (water2(sy1,x1) * water2(sy1,x2) * plast2(sy1,y2) ) / der_temp(sy1)
    else : 
        res =0
    return res


############# Optimal strategies (quasi-equilibrium) #################################

opt2 =[]

for i in range(len(Y2)) :
    y = Y2[i]
    if len( np.where(temp(S)>=y)[0]) >0 :
        ind = np.where(temp(S)>=y)[0][0]
    else: 
        ind=len(S)-1
    wtr = water(S[ind],X2)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind2= np.where(wtr<0.001)[0][0]
    else : 
        ind2= len(X2)-1
    res = X2[ind2]
    opt2.append(res)
   

optcc =[]

for i in range(len(Y2)) :
    y = Y2[i]
    if len( np.where(temp2(S)>=y)[0]) >0 :
        ind = np.where(temp2(S)>=y)[0][0]
    else: 
        ind=len(S)-1
    wtr = water2(S[ind],X2)
    if len(np.where(wtr<0.01)[0]) > 0 :
        ind2= np.where(wtr<0.001)[0][0]
    else : 
        ind2= len(X2)-1
    res = X2[ind2]
    optcc.append(res)
   
sigmax = 50
sigmay = 1
def dxdy(Z):
    x = Z[0]
    y = Z[1]
    dxdt = sigmax*(-derx_a2(x, y) + a2(x, y) * derx_rho2(x, x, y, y) / rho2(x, x, y, y) + a2(x, y) / (2 * x))
    dydt = sigmay*(-dery_a2(x, y) + a2(x, y) * dery_rho2(x, x, y, y) / rho2(x, x, y, y))
    res = [dxdt, dydt]
    return res

    
###################################### TRAJECTORIES ##################################
xmin, xmax, xstep = 5, 200, 12
ymin, ymax, ystep =5, 55, 12
tf= 80 #time steps
t_span = (0, tf)  # Time span from t=0 to t=10
t_eval = np.linspace(0, tf, tf)  # Evaluate at 100 time points between 0 and 10

trajX = np.zeros((144,tf))
trajY = np.zeros((144,tf))
 
   # range of initial points 
xx =np.linspace(xmin, xmax, xstep)
yy = np.linspace(ymin, ymax, ystep)


i=0
for x0 in xx:
    for y0 in yy :
        y0= np.array([x0,y0])
        solution = solve_ivp(dxdy, t_span, y0, t_eval=t_eval, method='RK45')
        trajX[i,:] = solution.y[0]
        trajY[i,:] = solution.y[1]
        nameX = 'X' + str(i) + '.txt'
        nameY = 'Y' + str(i) + '.txt'
        np.savetxt(nameX, solution.y[0])
        np.savetxt(nameY, solution.y[1])
        i=i+1
     
fig =plt.figure(figsize=(12, 6)) 
ax = plt.subplot(111)
ax.plot(opt2,Y2, c='b', label='Original quasi-equilibrium',linewidth=3)
ax.plot(optcc,Y2, c='r', label='New quasi-equilibrium',linewidth=3)
plt.xlim(0,199.6)
plt.ylim(0,56)
for i in range(144) :
    ax.plot(trajX[i,:],trajY[i,:], c='green')
    
plt.legend(fontsize=14)


plt.xlabel('Number of seeds (X)',fontsize=20)
plt.ylabel('Dormancy temperature (Y)',fontsize=20)
plt.title('Trajectories after temperature and precipitation shift',fontsize=20)

###################################################################################

from scipy.interpolate import make_interp_spline

x= np.array(Y2)
y = np.array(opt2)
x_smooth = np.linspace(x.min(), x.max(), 200)  # Plus de points pour lisser
spline = make_interp_spline(x, y, k=2)  # k=3 pour une spline cubique
y_smooth = spline(x_smooth)

# Affichage
plt.plot(x, y, 'o', label="Points bruts")
plt.plot(x_smooth, y_smooth, label="Lissage spline")
plt.legend()
plt.show()

############################################# VECTOR FIELD #############################################
sigmaX= 50
sigmaY = 0.2

def vector_field(x, y):  ### original
    dxdt = sigmaX*( -derx_a(x, y) + a(x, y) * derx_rho(x, x, y, y) / rho(x, x, y, y) + a(x, y) / (2 * x))
    dydt = sigmaY*( -dery_a(x, y) + a(x, y) * dery_rho(x, x, y, y) / rho(x, x, y, y))
    return dxdt, dydt

def vector_field(x, y):  ### after climate shifts
    dxdt = sigmaX*(-derx_a2(x, y) + a2(x, y) * derx_rho2(x, x, y, y) / rho2(x, x, y, y) + a2(x, y) / (2 * x))
    dydt = sigmaY*( -dery_a2(x, y) + a2(x, y) * dery_rho2(x, x, y, y) / rho2(x, x, y, y))
    return dxdt, dydt

x = np.linspace(10, 120, 15)  # Start from 0.1 to avoid division by zero
y = np.linspace(0.1, 55, 15)   # Start from 0.1 to avoid division by zero
X, Y = np.meshgrid(x, y)


U, V = np.zeros(X.shape), np.zeros(Y.shape)

# Compute the vector components for each point in the grid
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        U[i, j], V[i, j] = vector_field(X[i, j], Y[i, j])

speed = np.sqrt(U**2 + V**2)

# Normalize the vectors to unit vectors
U_norm = U 
V_norm = V 
#################################################################
sigmax = 50
sigmay = 0.2
def dxdy(t,Z):
    x = Z[0]
    y = Z[1]
    dxdt = sigmax*(-derx_a2(x, y) + a2(x, y) * derx_rho2(x, x, y, y) / rho2(x, x, y, y) + a2(x, y) / (2 * x))
    dydt = sigmay*(-dery_a2(x, y) + a2(x, y) * dery_rho2(x, x, y, y) / rho2(x, x, y, y))
    res = [dxdt, dydt]
    return res


def dxdy(t,Z):
    x = Z[0]
    y = Z[1]
    dxdt = sigmax*(-derx_a(x, y) + a(x, y) * derx_rho(x, x, y, y) / rho(x, x, y, y) + a(x, y) / (2 * x))
    dydt = sigmay*(-dery_a(x, y) + a(x, y) * dery_rho(x, x, y, y) / rho(x, x, y, y))
    res = [dxdt, dydt]
    return res


tf= 300 #time steps
t_span = (0, tf)  # Time span from t=0 to t=10
t_eval = np.linspace(0, tf, tf)  # Evaluate at 100 time points between 0 and 10

y0 = np.array([opt2[20],Y2[20]])
#y2 = np.array([opt2[35],Y2[35]])
#y0 = np.array([70,25])
solution = solve_ivp(dxdy, t_span, y0, t_eval=t_eval, method='RK45')

#solution2 = solve_ivp(dxdy, t_span, y2, t_eval=t_eval, method='RK45')
#####
plt.plot(solution3.y[0], t_eval, label='little mortality')
#plt.plot(solution2.y[0], t_eval, label='no mortality')
plt.plot(solution1.y[0], t_eval, label='little mortality from C')
plt.xlabel('Number of seeds (X)')
plt.ylabel('time t')
plt.legend()
###################################################################################
fig =plt.figure(figsize=(12, 6)) 
ax = plt.subplot(111)
# scale taille de fleches 
ax.quiver(X, Y, U_norm, V_norm, angles='uv', scale_units='xy' , scale=0.22, color='limegreen',width=0.003) #, cmap=cmap, norm=norm)
plt.plot(opt2,Y2, c='b', label='Original quasi-equilibrium',linewidth=3)
plt.plot(optcc,Y2, c='green', label='New quasi-equilibrium',linewidth=3)

#plt.scatter(opt2[20],Y2[20],linewidths=5, c='black')
#plt.plot(solution3.y[0][:49], solution3.y[1][:49], color='black', linewidth=3, label= 'Initial position')

plt.scatter(opt2[20],Y2[20],linewidths=6, c='black',label= 'Initial position')
#plt.scatter(opt2[35],Y2[35],linewidths=5, c='black')
plt.plot(solution.y[0], solution.y[1], color='black', linewidth=3)
#plt.plot(solution2.y[0][:11], solution2.y[1][:11], color='black', linewidth=3)
plt.scatter(solution.y[0][-1], solution.y[1][-1],marker='*', color='black', linewidth=6,label= 'Final position')
#plt.scatter(solution2.y[0][10], solution2.y[1][10],marker='*', linewidth=4,color='black')
plt.legend(fontsize=13, loc='lower left')
plt.grid()
plt.xlabel('Number of seeds (X)',fontsize=17)
plt.ylabel('Dormancy temperature (Y)',fontsize=17)
plt.title('Vector field with slow Y after a big precipitation shift' ,fontsize=17)
plt.xlim(10,119.8)
plt.ylim(0,55)

############################################## temporal plots ############################################
########## X, Y trajectories 

fig =plt.figure(figsize=(12, 6)) 
tf2= 100
t_eval2 = np.linspace(0, tf2, tf2)
plt.plot(t_eval2, np.repeat(opt2[20], tf2), c='b', label='X(t)')
plt.plot(t_eval2, np.repeat(Y2[20], tf2), c='r', label='Y(t)')
plt.plot(t_eval+np.repeat(tf2,tf), solution.y[0], c='b')
plt.plot(t_eval+np.repeat(tf2,tf), solution.y[1], c='r')
plt.xlabel('time')
plt.plot(np.repeat(tf2,tf2), np.linspace(min(solution.y[1]),max(solution.y[0]),tf2), c='grey', linestyle='--', label='Climate Shift')
plt.legend()


##########  Dormancy 

fig =plt.figure(figsize=(12, 6)) 
if len( np.where(temp(S)>=Y2[20])[0]) >0 :
    old_S = S[np.where(temp(S)>=Y2[20])[0][0]]
else: 
    old_S=S[len(S)-1]
old_S= np.repeat(old_S, tf2)
new_S = np.zeros(tf) 
for i in range(tf) :
    if len( np.where(temp2(S)>=solution.y[1][i])[0]) >0 :
        new_S[i] = S[np.where(temp2(S)>=solution.y[1][i])[0][0]]
    else: 
        new_S[i]= S[len(S)-1]
    
plt.plot(t_eval2, old_S, c='orange', label='Beginning of dormancy')
plt.plot(t_eval+np.repeat(tf2,tf), new_S, c='orange')
plt.plot(np.repeat(tf2,tf2), np.linspace(min(new_S),max(old_S),tf2), c='grey', linestyle='--', label='Climate Shift')
plt.legend()


################ death rate 
fig =plt.figure(figsize=(12, 6)) 
old_d = a(opt2[20], Y2[20])
old_d = np.repeat(old_d, tf2)
new_d = np.zeros(tf)
for i in range(tf) : 
    new_d[i] = a2(solution.y[0][i], solution.y[1][i])

plt.plot(t_eval2, old_d , c='black', label= 'Death rate')
plt.plot(t_eval+np.repeat(tf2,tf), new_d, c='black')
plt.plot(np.repeat(tf2,tf2), np.linspace(0,max(new_d),tf2), c='grey', linestyle='--', label='Climate Shift')
plt.legend()





