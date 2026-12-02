import numpy as np
import matplotlib.pyplot as plt
import wave_functions as wf

Pres=1 #Pa
noise_factor=65
hmin=0.1
tmin=1
tmax=20
df=0.001

frequency=np.arange(1/tmax,1/tmin,df)
z_vect=np.arange(1,20,0.5)
f_cut=np.zeros_like(z_vect, dtype=float)
kh_cut=np.zeros_like(z_vect, dtype=float)
kh_min=np.zeros_like(z_vect, dtype=float)

plt.figure()
for noise_factor in [10, 65, 150]:
    for ii,z in enumerate(z_vect):
        k_number = wf.solve_dispersion_wavenumber(
                        frequency, z
                    )
        
        kk = wf.pressure_response_factor(k_number,z,-z)
        correct=1/kk**2

        hp2min=hmin**2/correct
        #id_fc=np.where(hp2min>=(noise_factor*Pres**2))[0][-1]

        id_fc=np.where((1/kk)<=(9.8*1025*hmin/(2*noise_factor*Pres)))[0][-1]

        f_cut[ii]=frequency[id_fc]
        kh_cut[ii]=k_number[id_fc]*z
        kh_min[ii]=k_number[0]*z

    plt.plot(z_vect,f_cut,'-o',label=f'$\\alpha_n={noise_factor}$')
plt.ylabel("Cutoff Frequency [Hz]")
plt.xlabel("Depth [m]")
plt.legend()
plt.grid()
plt.savefig("./figures/SI2_2_f_cut_vs_depth.png",dpi=300)

plt.figure()
plt.plot(z_vect,f_cut)
plt.plot(z_vect,f_cut*1.1)
plt.grid()
plt.ylabel("Cutoff Frequency [Hz]")
plt.xlabel("Depth [m]")

plt.figure()
plt.plot(z_vect,1/f_cut)
plt.plot(z_vect,1/(f_cut+df*5))
plt.grid()
plt.ylabel("Min period [s]")
plt.xlabel("Depth [m]")

plt.figure()
plt.plot(z_vect,kh_cut)
plt.plot(z_vect,kh_min)

plt.grid()
plt.ylabel("Min k_max [s]")

plt.xlabel("Depth [m]")
plt.ylim(0,2)










