# Velocity-Verlet NVE MD for a LJ Fluid
# Vellcities are rescaled to achieve the desired
# temperature.
# The result for the PE energy and radial distribution
# function should be compared with those
# generated from the MC code.
# ============================================
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import math
import random

epsilon = 1.0   #strength of the LJ interaction
temp = 2.53     # temperature
nscale = 2000   # steps to adjust the velocities
neqlb = 2000    # steps to equibriate at a desired temp
nmeas = 4000    # measurements steps to collect data
nevery = 10  # how often data is recorded
ndata = nmeas/nevery
nmax = 200
npart=108
rho=0.636
iseed = 677691
rcut = 2.5
rcutsq = rcut*rcut
dt = 0.001
dtsq=dt*dt
f_coeff=48.0*dtsq*0.5
vflag='MB'
initial_config='read'

scale_npart=npart/(npart-1)
ke_to_temp = 2.0/(3.0*(npart-1))
random.seed(iseed)
np.random.seed(iseed)

sidex= (npart/rho)**(1.0/3.0)
sidey= sidex
sidez=sidex
sidexh = sidex*0.5
sideyh = sidey*0.5
sidezh = sidez*0.5

av_ke=0.0
av_pe = 0.0
av_tote=0.0
av_temp = 0.0

fx=np.zeros(npart)
fy=np.zeros(npart)
fz=np.zeros(npart)

# files to be opned to record data'
f_summary=open("LJ_MD3D_Summary.dat","w")
f_xyz=open("LJ_MD3D_VMD-coordinates.xyz","w")
f_energy=open("LJ_MD3D-energy.dat","w")
f_pe=open("LJ_MD3D-pe.dat","w")
f_rav_energy=open("LJ_MC3D-rav.dat","w")

print(' NVT simulation of LJ particles')
print(' npart =',npart,'temp =',temp,'density =',rho)
print('  sidex     sidey      sidez')
print(f" {sidex:.3f} {sidey:.3f} {sidez:.3f}")

print(' nscale neqlb   nmeas   nevery')
print(nscale,neqlb,nmeas,nevery)
print(' rcut =',round(rcut,4),' dt = ',round(dt,4))
print(' number of statistics = ',nmeas/nevery)

print(' NVT simulation of LJ particles',file=f_summary)
print(' npart =',npart,'temp =',temp,'density =',rho,\
                                          file=f_summary)
print('  sidex     sidey      sidez',file=f_summary)
print(f" {sidex:.3f} {sidey:.3f} {sidez:.3f}",file=f_summary)
print(' nscale neqlb   nmeas   nevery',file=f_summary)
print(nscale,neqlb,nmeas,nevery,file=f_summary)
print(' rcut =',rcut,' dt = ',dt,file=f_summary)
print(' number of statistics = ',nmeas/nevery,file=f_summary)

if (initial_config =='read'):
    xyz=np.loadtxt("LJ-xyz.dat",usecols=(0,1,2,3),\
                       dtype=float,unpack=True) 
    x=xyz[1]
    y=xyz[2]
    z=xyz[3]

#   Function definitions 
# define a function to calculate the total energy
# ================================================
for i in range (npart):
    x[i]=x[i]-sidex*int(x[i]/sidexh)
    y[i]=y[i]-sidey*int(y[i]/sideyh)
    z[i]=z[i]-sidez*int(z[i]/sidezh)
    
def elj(x,y,z):    
    epot=0.0
    for i in range(npart-1):
        
        for j in range(i+1,npart):
            xx = x[i]-x[j]
            yy = y[i]-y[j]
            zz = z[i]-z[j]

            xx =xx - sidex*int(xx/sidexh)
            yy =yy - sidey*int(yy/sideyh)
            zz =zz - sidez*int(zz/sidezh)

            rsq = xx*xx + yy*yy + zz*zz
            
            if (rsq <= rcutsq):
                r2i = 1.0/(rsq)
                r6i = r2i*r2i*r2i
                r8i = r6i*r2i
                epot_ij=r6i*(r6i-1.0)
                epot = epot + epot_ij
#                print(i,j,round(epot_ij,3),round(esum,3))
    epot=4.0*epot
    return epot

epot=elj(x,y,z)
print(f" initial energy for the MC xyz= ',{epot:.5f}")

# define a function to calculate the MB distribution of
# velocities 
# ================================================
def Maxwell():     
    vel=np.zeros(npart)
    for iter in range(nmax):
        for i in range(0,npart,2):
            if (vel[i] == 0.0):
                u1=np.random.rand()
                u2=np.random.rand()
                v1=2.0*u1-1.0
                v2=2.0*u2-1.0
                s=v1*v1+v2*v2
                r=-2.0*np.log(s)/s
                if (r > 0.0):  
                    sqrt_r=np.sqrt(r)    
                    v1=v1*sqrt_r
                    v2=v2*sqrt_r
                    vel[i]=v1
                    vel[i+1]=v2
                else:
                    break
    return(vel)

# define a function to calculate the LJ forces and energy
# ======================================================
def fxyz(epot,x,y,z):
    epot = 0.0
    fx=np.zeros(npart)
    fy=np.zeros(npart)
    fz=np.zeros(npart)
    
    for i in range(npart-1):
        xi = x[i]
        yi = y[i]
        zi = z[i]
        
        for j in range(i+1,npart):
            xx = xi-x[j]
            yy = yi-y[j]
            zz = zi-z[j]
            
            xx =xx - sidex*int(xx/sidexh)
            yy =yy - sidey*int(yy/sideyh)
            zz =zz - sidez*int(zz/sidezh)
            
            rsq = xx*xx + yy*yy + zz*zz
            
            if (rsq <= rcutsq):
                
                r2i = 1.0/(rsq)
                r6i = r2i*r2i*r2i
                r8i = r6i*r2i
                epot_ij=r6i*(r6i-1.0)
                epot = epot + epot_ij
                
                dvdr=r8i*(r6i-0.5)
                
                fijx=xx*dvdr
                fx[i]=fx[i]+fijx
                fx[j]=fx[j]-fijx
                
                fijy=yy*dvdr
                fy[i]=fy[i]+fijy
                fy[j]=fy[j]-fijy
                
                fijz=zz*dvdr
                fz[i]=fz[i]+fijz
                fz[j]=fz[j]-fijz  
                
    epot = 4.0*epot
    
    fx=fx*f_coeff
    fy=fy*f_coeff
    fz=fz*f_coeff
    
    return(epot,fx,fy,fz)

def k_temp():  #  Temperature
    vxsq=np.square(vx)
    vysq=np.square(vy)
    vzsq=np.square(vz)
    vsq = np.mean(vxsq+vysq+vzsq)
    vsq=vsq/dtsq
    t_inst = (vsq/3.0)*scale_npart
    return t_inst

def k_energy():     # Kinetic energy
    vxsq=np.square(vx)
    vysq=np.square(vy)
    vzsq=np.square(vz)
    vsq = np.sum(vxsq+vysq+vzsq)
    vsq=vsq/dtsq
    ken = 0.5*vsq
    return ken

# End of function definitions
# velocities are sampled either from a random
# or from an MB distribution with average
# velocities along x,y, and z directions are zero

vx=np.zeros(npart)
vy=np.zeros(npart)
vz=np.zeros(npart)

if (vflag =='random'):
    print(' initial velocities are drawn from \
                     uniform random numbers')
    for i in range(npart):
        vx[i] = (random.random()-0.5)
        vy[i] = (random.random()-0.5)
        vz[i] = (random.random()-0.5)
        
elif (vflag =='MB'):
    print(' initial velocities are drawn from MB distribution')
    vx=Maxwell()
    vy=Maxwell()
    vz=Maxwell()
    
# set average velocities along x,y, and z to be  zero    
av_vx = np.mean(vx)
av_vy = np.mean(vy)
av_vz = np.mean(vz)


vx=vx-av_vx
vy=vy-av_vy
vz=vz-av_vz

# calculate average temperature from 0.5KE = (3/2)(NK_B)T
ke=k_energy()*dtsq
t_init=ke*ke_to_temp
t_scale=np.sqrt(temp/t_init)
print(f" KE {ke:.4f} t_init {t_init:.4f}")

print (' velocities will be rescaled now')
vx=vx*t_scale
vy=vy*t_scale
vz=vz*t_scale

# define KE, PE, and totE arrays

ke_array=[]
pe_array=[]
etot_array=[]
temp_array=[]

rav_tote_array=[]
rav_pe_array=[]
rav_ke_array=[]
rav_temp_array=[]

# scale velocities by dt so that it has the dimension of length

vx=vx*dt
vy=vy*dt
vz=vz*dt

fx=np.zeros(npart)
fy=np.zeros(npart)
fz=np.zeros(npart)  

for i in range(npart):
    fx[i] = (random.random()-0.5)*f_coeff
    fy[i] = (random.random()-0.5)*f_coeff
    fz[i] = (random.random()-0.5)*f_coeff
        
av_fx = np.mean(fx)
av_fy = np.mean(fy)
av_fz = np.mean(fz)


fx=fx-av_fx
fy=fy-av_fy
fz=fz-av_fz

#for i in range(npart):
#    print(i,vx[i],fx[i])
# The MD program starts here
# ==========================
             
print(' Start MD loop')
imeas = 0
pe=elj(x,y,z)
print(' PE at the beginning of MD = ',round(pe,3))   
ken=k_energy()
print(' KE at the beginning of MD = ',round(ken,3))
t_init=ken*ke_to_temp
print(' T at the beginning of MD = ',round(t_init,3))   
#exit()

# BD simulation starts here
# MD steps upto nscale are used to achieve the
# desired temperature by rescaling the velocities

for itime in range (nscale+neqlb+nmeas):
 
    x=x+vx+fx
    y=y+vy+fy
    z=z+vz+fz

    vx = vx + fx
    vy = vy + fy
    vz = vz + fz
  

    for i in range (npart):
        x[i]=x[i]-sidex*int(x[i]/sidexh)
        y[i]=y[i]-sidey*int(y[i]/sideyh)
        z[i]=z[i]-sidez*int(z[i]/sidezh)
     
# force subroutine comes here
    f_all = fxyz(epot,x,y,z)
    epot = f_all[0]
    fx=f_all[1]
    fy=f_all[2]
    fz=f_all[3]
# ===========================

    vx = vx + fx
    vy = vy + fy
    vz = vz + fz

    ke=k_energy()
    t_init=ke*ke_to_temp
    t_scale=np.sqrt(temp/t_init)

    if (itime%nevery == 0):
        
        ke=k_energy()
        t_init=ke*ke_to_temp
        etot = ke + epot

        if (itime <= nscale):
            if (itime%(nevery*10) == 0):
                t_scale=np.sqrt(temp/t_init)
# print(' velcity is being scaled to adjust the temperature to ',temp)
                print(f"{itime} {epot:.3f} {ke:.3f} {etot:.3f} {t_init:.3f} {t_scale:.3f}")
                for i in range (npart):
                    vx[i]=vx[i]*t_scale
                    vy[i]=vy[i]*t_scale
                    vz[i]=vz[i]*t_scale
        if ( itime == nscale):
            print(' velocity rescaling ended ')
        if (itime  > nscale  ):
            if ( itime < neqlb):
                print(f"{itime} {epot:.3f} {ke:.3f} {etot:.3f} {t_init:.3f} {t_scale:.3f}")
        if ( itime == nscale+neqlb):
            av_ke=0.0
            av_pe = 0.0
            av_tote=0.0
            av_temp = 0.0
            ke_array=[]
            pe_array=[]
            etot_array=[]
            temp_array=[]
            rav_tote_array=[]
            rav_pe_array=[]
            rav_ke_array=[]
            rav_temp_array=[]
            imeas = 0

            print(' Measurements begin  ')
        if (itime > neqlb):
            imeas=imeas+1
            ke_array.append(ke)
            pe_array.append(epot)
            etot_array.append(etot)
            temp_array.append(t_init)
            
            av_ke=av_ke + ke
            r_ke = av_ke/imeas
            av_pe=av_pe + epot
            av_temp = av_temp + t_init
            
            r_pe = av_pe/imeas
            av_tote=av_tote + etot
            r_tote = av_tote/imeas
            r_temp = av_temp/imeas
            rav_pe_array.append(r_pe)
            rav_ke_array.append(r_ke)
            rav_tote_array.append(r_tote)
            rav_temp_array.append(r_temp)
            
            print(f"{imeas:>2}  {itime:>10} {epot:.3f}  {ke:.3f}  {etot:.3f}  {t_init:.3f}  {t_scale:.3f}") 
            print(f"{itime:>10} {r_ke:.3f}  {r_pe:.3f}  {r_tote:.3f}",file=f_rav_energy) 
            print(npart,file=f_xyz) 
            print(' ',file=f_xyz)
            for k in range(npart):
                print('Ag', "%.8f"% x[k],"%.8f"% y[k],"%.8f"% z[k],file=f_xyz)
                
av_ke=np.mean(ke_array)
ke_std=np.std(ke_array)
av_pe=np.mean(pe_array)
pe_std=np.std(pe_array)
av_tot=np.mean(etot_array)
etot_std=np.std(etot_array)
av_temp=np.mean(temp_array)
temp_std = np.std(temp_array)

print(f" average KE {av_ke:.3f} +/- {ke_std:.3f}")
print(f" average PE {av_pe:.3f} +/- {pe_std:.3f}")
print(f" average KE {av_tot:.3f} +/- {etot_std:.3f}")
print(f" average temp {av_temp:.3f} +/- {temp_std:.3f}")
print(f" number of measurements {imeas}")

print(f" average KE {av_ke:.3f} +/- {ke_std:.3f}",
                                file=f_summary)
print(f" average PE {av_pe:.3f} +/- {pe_std:.3f}",
                                file=f_summary)
print(f" average KE {av_tot:.3f} +/- {etot_std:.3f}",
                                file=f_summary)
print(f" average temp {av_temp:.3f} +/- {temp_std:.3f}",
                                file=f_summary)
print(f" number of measurements {imeas}",file=f_summary)

time_array = np.arange(imeas)

plt.figure(figsize=(12, 8)) 
plt.plot(time_array,ke_array,label='KE')
plt.plot(time_array,pe_array,label='PE')
plt.plot(time_array,etot_array,label='Tot E')
plt.title('KE, PE, and Etot versus MD steps',c='b',fontsize=20)
plt.xlabel(" MD time",fontsize=20,c='b')
plt.ylabel(r"$V_{LJ}/\epsilon$",fontsize=20,c='b')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20,loc='upper right')
plt.tight_layout()
plt.savefig("LJ-MD3D_energy_t.pdf")
plt.show() 

plt.plot(time_array, temp_array, 'o', markersize=8, label='T',color='g')
plt.axhline(y=av_temp, color='g', linestyle='--', linewidth = 2,label=f'Average T = {av_temp:.2f}')
# Fixed this line
plt.title('T versus MD steps', c='b', fontsize=20)
plt.xlabel("MD time", fontsize=20, c='g')
plt.ylabel("T", fontsize=20, c='g')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=14)  # Don't forget to add this to show the labels!
plt.tight_layout()
plt.savefig("LJ-MD3D_temp_t.pdf")
plt.show()


plt.plot(time_array,pe_array,'o', markersize=8, label='PE',color='r')
plt.axhline(y=av_pe, color='r', linestyle='--',linewidth = 2,label=f'<PE> = {av_pe:.2f}')
plt.title('PE versus MD steps',c='b',fontsize=20)
plt.xlabel(" MD time",fontsize=20,c='green')
plt.ylabel("PE",fontsize=20,c='green')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20)
plt.tight_layout()
plt.savefig("LJ-MD3D_PE_t.pdf",dpi=300, bbox_inches='tight')
plt.show() 

plt.plot(time_array,rav_pe_array, label='Running average PE',color='r')
plt.xlabel(" MD time",fontsize=20,c='red')
plt.ylabel("<PE(t)> ",fontsize=20,c='red')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20) 
plt.tight_layout()
plt.savefig("LJ-MD3D_running_avpe.pdf")
plt.show()

plt.plot(time_array,rav_ke_array,label='Running average KE',color='orange')
plt.xlabel(" MD time",fontsize=20,c='orange')
plt.ylabel("<KE(t)> ",fontsize=20,c='orange')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20) 
plt.tight_layout()
plt.savefig("LJ-MD3D_running_avke.pdf")
plt.show()

plt.plot(time_array,rav_tote_array,label='Running average Tot E',color='purple')
#plt.title(' <E(t)> as a function of MD steps',c='purple',fontsize=20)
plt.ylabel("Total E ",fontsize=20,c='purple')
plt.xlabel(" MD time",fontsize=20,c='purple')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20) 
plt.tight_layout()
plt.savefig("LJ-MD3D_running_ave.pdf")
plt.show()

plt.plot(time_array,rav_temp_array,label='Running Average T',color='g')
#plt.title('<T(t as a function of MD steps',c='b',fontsize=20)
plt.ylabel("Temperature ",fontsize=20,c='g')
plt.xlabel(" MD time",fontsize=20,c='g')
plt.tick_params(axis='both', labelsize=20)
plt.legend(fontsize=20) 
plt.tight_layout()
plt.savefig("LJ-MD3D_running_avtemp.pdf")
plt.show()

final_xyz=open("LJ_MD_last_config.dat","w")
for i in range(npart):
    print(i,x[i],y[i],z[i],file=final_xyz)

fig=plt.figure()
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x,y,z,c='b',marker='o')
plt.title('Particle coordinates at the end',c='b')
ax.set_xlabel('x axis',c='b',fontsize=16)
ax.set_ylabel('y axis',c='b',fontsize=16)
ax.set_zlabel('z axis',c='b',fontsize=16)
plt.savefig("LJ_MD3D_final_xyz.pdf")
plt.show()



for i in range (imeas):
    print(time_array[i],pe_array[i],file=f_pe)
