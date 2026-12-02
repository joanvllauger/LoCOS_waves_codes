% per mirar l'onadetes del la marquesa febrer 2025

clear all;
close all;
%declaració de variables

SI=1;
NO=0;
PI=3.1416;
n_capsalera=1;

%llegeixo les dades
nom='ONA65'
nom_ent=strcat(nom,'.DAT')
nom_sor=strcat(nom,'_c.dat')
fitxer=fopen(nom_ent,'rt');
dades_onatge=load(nom_ent);

%compta registres 
n_registres=0;
while fgets(fitxer)~=-1
   n_registres=n_registres+1;
end
frewind(fitxer);
    
%inici=n_registres-144*15; final=n_registres-1;
inici=1; final=n_registres-1;

temp=dades_onatge(inici:final,1);
pres=dades_onatge(inici:final,2);

