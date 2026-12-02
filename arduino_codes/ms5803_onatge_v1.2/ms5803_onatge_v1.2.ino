/******************************************************************************
  MS5803 onatge enregistra grups de 1024 dades de pressió per al càlcul d'ones, en intervals determinats per TPL5110

 Datalogger+RTC+sensors TEMP/PRESS amb dos modes de funcionament: temporitzat amb TPL5110 per estalvi d'energia, o en mode continu (1Hz aprox)

 components:
 SAMD21 minibreakout
 DS3231
 SD shift sparkfun
 tpl5110
 Sensors:  ms5803

 connexions segons datalogger v05.fzz

 Codi preparat per al projecte SECOSTA de la UIB / COB, per a ser utilitzat pels centres d'ensenyament participants.
 Modificat per al projecte de cooperació UPC-Panamà 


 11/04/22 adapto a samd21 i ms5803 onatge (a partir de onadeta scl3300)
 21/04/22 nota important: connectar A1 al DL05 fa alguna cosa estrayna i estronca l'alimentació amb TPL5110. El trec
 
 ******************************************************************************/
/////////////////////////////////////////////////////////////77
//COSES SAMD21
//////////////////////////////////////////////////////////
//REDEFINICIÓ PORT SÈRIE PER SAMD21
#if defined (ARDUINO_ARCH_SAMD)
#define Serial SerialUSB
#endif
    
/////////////////////////////////////////////////////////
// coses de la SD
////////////////////////////////////////////////////////
#include <SPI.h>
#include <SD.h> 

const int chipSelect = 8; //CHIP SELECT 8 PER LA MICRO SD SHIFT DE SPARKFUN; ALTRES ADAFRUIT 10

#define LOG_FILE_PREFIX "ona" 
#define LOG_FILE_SUFFIX_DADES "dat" 
#define LOG_FILE_SUFFIX_ESP "esp" 
#define LOG_FILE_SUFFIX_GENERAL "txt"
#define MAX_LOG_FILES 1000  
#define MIDA_MAX 500000 // en bytes, canviar pel que convingui. 500000 són aprox 1 setmana a 1mn
char logFileName[13]; // Char string to store the log file name

#define CAPSALERA1 "ms5803 onatge"
#define CAPSALERA2 "data,hora,temp_ms5803,pres_ms5803,"

////////////////////////////////////////////////////////////////////
//INTERVALS MESURA I FFT
//////////////////////////////////////////////////////////////////////
#define int_mostreig 250 //interval de mostreig en ms
#define t_mesura int_mostreig-20 //temps en ms que està mesurant per obtenir un promig de mesures. 20 perquè son 20ms auxiliars (escriptura etc)
#define n_fft 1024 //num de mostres per fer una fft !!!!!!!!!!!MAXIM 1024!!!!!!!!!!!!!!!!!!!!!

float dt=(float)int_mostreig/1000; //en s
float t_max=20; //s
float t_min=1; //s

#include <arduinoFFT.h>
arduinoFFT FFT = arduinoFFT(); /* Create FFT object */

int num_reg=0; //comptador de registres obtinguts


////////////////////////////////////
//PER TPL5110
//////////////////////////////////
#define DONEPIN 4   //Sortida d'aquest arduino

////////////////////////////////////////////////////////////////////////////
// COSES DEL RELLOTGE DS3231 (I2C) I ESTAVLI D'ENERGIA 
////////////////////////////////////////////////////////////////////////////
#include <Wire.h>
#include <RTClib.h>
//#include <RTClibExtended.h>

RTC_DS3231 rtc;
DateTime ara;
//#define wakePin 2    //No el fem servir si el ritme el marca el TPL5110

/////////////////////////////////////////////////////////////////
//SENSORS
///////////////////////////////////////////////////////////////////

///////////////////////////////////////////
//MS5803
/////////////////////////////////////////////
  #include <SparkFun_MS5803_I2C.h>
  MS5803 sensor_ms5803(ADDRESS_HIGH);

////////////////////////////////////////////////7
//SETUP
////////////////////////////////////////////////
void setup() {

    char any[4];char mes[3];char dia[3];char hora[3];char minut[3];char segon[3];
    String aux_str="";

        //TPL5110
    pinMode(DONEPIN, OUTPUT);
    digitalWrite(DONEPIN, LOW);

    delay(1000); // que s'escalfi tot un poc
    Serial.begin(9600); //INICIALITZA PORT SERIE (NOMÉS PER CONTROL I DEBUG)
    delay(1000); //SAMD21 necessita un temps...
    Serial1.begin(9600); //INICIALITZA PORT SERIE (NOMÉS PER CONTROL I DEBUG)
    delay(1000); //SAMD21 necessita un temps...
    
    ////////////////////////////////////////////
    //RELLOTGE DS3231
    ////////////////////////////////////////////
    Wire.begin();
    rtc.begin(); // inicialitza el rellotge
    Serial.println("comencem");
    Serial1.println("comencem");

    
    posa_hora();
    //if (rtc.lostPower()) { rtc.adjust(DateTime(F(__DATE__), F(__TIME__))); }
    //rtc.adjust(DateTime(F(__DATE__), F(__TIME__)));

    ////////////////////////////////////////////
    // TARJA SD
    ////////////////////////////////////////////
    if (!SD.begin(chipSelect)) {
    Serial.println(F("ERROR SD"));
    Serial1.println(F("ERROR SD"));
    //return;
   }
 
   ////////////////////////////////////////////////////////////
   //SENSOR MS5803
   ///////////////////////////////////////////////////////////
      sensor_ms5803.reset();
      sensor_ms5803.begin();

 /*  
  //////////////////////////////////////////////////////////////////////////////////////////
  //INICIALITCAZIO DEL FITXER
  ///////////////////////////////////////////////////////////////////////////////////////////
      nom_fitxer();
      File logFile = SD.open(logFileName, FILE_WRITE); // obrim el fitxer de dades, si ho fem bé escrivim les dades i el tanquem
      if(!logFile) {Serial.println("ERROR SD");             }
      if(logFile){ }
      logFile.close();
      delay(100); //per deixar que SD tanqui bé
*/

 

  
} //DEL SETUP


/////////////////////////////////////////////////////////////////////////777
//LOOOOOOOOOP
/////////////////////////////////////////////////////////////////////////////
void loop()
  {
  
    float aux_float,temp_ms5803, pres_ms5803;
    long durada;
    int i, n;

    unsigned long t[n_fft],t_mostra,inici;
    double temps[n_fft],pres[n_fft], fft_r[n_fft], fft_i[n_fft];
    short int fft[n_fft];
    int n_fmin,n_fmax;
    float aux1,aux2,m0,m1,m2,Hm0,Tm01,Tm02,Tp;
    double p_promig;

    char any[4];char mes[3];char dia[3];char hora[3];char minut[3];char segon[3];
    String aux_str="";String registre_onatge="";


     //CALCULS PREVIS
    aux1=(float)n_fft*dt/t_max;
    n_fmin=(int)aux1;
    n_fmax=(int)(n_fft*dt/t_min);

    //lectura hora DS3231
    ara=rtc.now();
    String any_str=String(ara.year());
    sprintf(mes, "%02d", ara.month());sprintf(dia, "%02d", ara.day());sprintf(hora, "%02d", ara.hour());sprintf(minut, "%02d", ara.minute());sprintf(segon, "%02d", ara.second());
    //lectura de n_fft mostres cada t_mesura ms
    p_promig=0;
    for (n=0;n<n_fft;n++) { //recollim una sèrie per fer-ne la fFT
      temp_ms5803=0; pres_ms5803=0; i=0; 
      inici=millis(); //
      while(millis()-inici <= t_mesura) { 
            i++;
            temp_ms5803 += sensor_ms5803.getTemperature(CELSIUS, ADC_512);
            pres_ms5803 += sensor_ms5803.getPressure(ADC_4096);      
        }
      temp_ms5803 /=(float)i; 
      pres_ms5803 /=(float)i;
      pres[n]=pres_ms5803; //amb això calcularem la fft
      temps[n]=(double)millis();
      p_promig+=pres_ms5803; //per després poder treure el promig
      //Serial.println(millis());
      Serial.print('.');
      Serial1.print('.');
    }
   Serial.println();
   Serial1.println();
   p_promig/=n_fft;
   //Serial.println(p_promig); 

   ///////////////////////////////////////////////////////////////////////
   //després de la mesura dels n_fft valors, calculo fft
   //////////////////////////////////////////////////////////////////////
   for (i=0;i<n_fft;i++){  fft_i[i]=0;  fft_r[i]=pres[i]-p_promig;/*Serial.print(i); Serial.print(',');Serial.println(fft_r[i]);*/} //
   

   //FFT.Windowing(fft_r, n_fft, FFT_WIN_TYP_RECTANGLE, FFT_FORWARD); // Weigh data 
   FFT.Compute(fft_r, fft_i, n_fft, FFT_FORWARD); // Compute FFT
   FFT.ComplexToMagnitude(fft_r, fft_i, n_fft); //  Compute magnitudes 

  /////////////////////////////////////////////////
  //CALCULS ESPECTRALS
  //////////////////////////////////////////// 
   m0=0;
   m1=0;
   m2=0;
   aux1=0;i=0; //per trobar el maxim

   //Serial.println("-------------------------------------------------------------------------");
   //Serial.println(n_fmin);
   //Serial.println(n_fmax);
   for(n=1;n<(n_fft/2+1);n++){
    //f[n]=n/(n_fft*dt); //VECTOR QUE CONTE LES FREQUENCIES DE CADA INDEX
    //SerialPort.println(String(f[n]));
    if (n<n_fmin||n>=n_fmax) {fft_r[n]=0;} //NOMÉS CALCULO COSES ENTRE FMIN I FMAX
    if (n>=n_fmin&&n<n_fmax) {
    //fft_r[n]=fft_r[n]/(sq(2*PI*(n/(n_fft*dt))));//integrar en t és dividir en f
      fft_r[n]=2*sq(fft_r[n])/sq(n_fft); //espectre. nfft factor de normalitzacio pel teorema de parseval. 
      fft_r[n]=fft_r[n]*(1-(1/(1+sq(sq(((n/(n_fft*dt))/(2/t_max))))))); //filtre passa alt ordre 4, ftall = 1/tmax
      // càlcul de moments
      m0=m0+fft_r[n];
      m1=m1+fft_r[n]*n/(n_fft*dt);
      m2=m2+fft_r[n]*sq(n/(n_fft*dt));  //definicio dels moments
      if (fft_r[n]>aux1) { i=n;aux1=fft_r[n]; } // busco el màxim espectral
     } 
    if(n>=n_fmax) {fft_r[n]=0;}
    //Serial.print(n);Serial.print(',');Serial.println(fft_r[n]);
   }
   
  //PARAMETRES ESPECTRALS
  Hm0=4*sqrt(m0); //en cm
  Tm01=m0/m1;
  Tm02=sqrt(m0/m2);
  Tp=n_fft*dt/i;

    /////////////////////////////////////////////////////////////////////////
    //ESCRIVIM
    ////////////////////////////////////////////////////////////////////////
    int num=index_fitxer(); //miro l'index que toca
  
    //faig el nom pel fitxer general 
    memset(logFileName, 0, strlen(logFileName)); // Clear logFileName string
    sprintf(logFileName, "%s.%s", LOG_FILE_PREFIX, LOG_FILE_SUFFIX_GENERAL);
    Serial.println(logFileName);
    Serial1.println(logFileName);

    File logFile = SD.open(logFileName, FILE_WRITE); // obrim el fitxer de dades, si ho fem bé escrivim les dades i el tanquem
    if(logFile) { 
      aux_str="";
      aux_str.concat(LOG_FILE_PREFIX+String(num));
      logFile.println(aux_str);                          //primera linia nom fitxer 
      Serial.println(aux_str);  
      aux_str="";
      aux_str.concat(String(any_str)+"/"+String(mes)+"/"+String(dia)+","+String(hora)+":"+String(minut)+":"+String(segon)); //segona linia l'hora
      logFile.println(aux_str);                           
      Serial.println(aux_str);  
      aux_str="";
      aux_str.concat(("n_fft :"+String(n_fft)+' '+"SI :"+String(t_mesura)+' '+"Tmin :"+String(t_min)+' '+"T_max :"+String(t_max))); //tercera linia parametres
      logFile.println(aux_str);                           
      Serial.println(aux_str);  
      aux_str="";
      aux_str=("Hm0 (cm) : "+String(Hm0)+", Tm02(s) :"+String(Tm02)+", Tm01(s) :"+String(Tm01)+",Tp(s) :"+String(Tp));  //quarta linia calculs espectrals
      logFile.println(aux_str); //resum dels càlculs espectrals
      Serial.println(aux_str);
      logFile.close();
    }
   delay(100); //per deixar que SD tanqui bé
   
      //faig el nom pel fitxer de dades de pressio, i hi ecric les dades mesurades
    memset(logFileName, 0, strlen(logFileName)); // Clear logFileName string
    sprintf(logFileName, "%s%d.%s", LOG_FILE_PREFIX, num, LOG_FILE_SUFFIX_DADES);
    Serial.println(logFileName);
    Serial1.println(logFileName);
   
    logFile = SD.open(logFileName, FILE_WRITE); // obrim el fitxer de dades, si ho fem bé escrivim les dades i el tanquem
    if(logFile) { 
      aux_str="";                       
      for(n=0;n<n_fft;n++) {
        aux_str.concat(String(n));aux_str.concat(",");
        //aux_str.concat(String(temps[n]));aux_str.concat(",");
        aux_str.concat(String(pres[n]));//aux_str.concat("\n");
        
        //aux_str.concat(String(n)+","+String(pres[n]));
        logFile.println(aux_str);
        Serial.println(aux_str);
        Serial1.println(aux_str);
        aux_str="";
        }
      logFile.close();
    }
    delay(100); //per deixar que SD tanqui bé
      
      
      //faig el nom pel fitxer de dades de espectre, i hi ecric les dades calculades
    memset(logFileName, 0, strlen(logFileName)); // Clear logFileName string
    sprintf(logFileName, "%s%d.%s", LOG_FILE_PREFIX, num, LOG_FILE_SUFFIX_ESP);
    Serial.println(logFileName);
    Serial1.println(logFileName);
   
    logFile = SD.open(logFileName, FILE_WRITE); // obrim el fitxer de dades, si ho fem bé escrivim les dades i el tanquem
    if(logFile) { 
      aux_str="";                  
      for(n=1;n<(n_fft/2+1);n++){
        aux_str.concat(String(n)+","+String(n_fft*dt/n)+","+String(fft_r[n]));
        logFile.println(aux_str);
        Serial.println(aux_str);
        Serial1.println(aux_str);
        aux_str="";
        }        
      logFile.close();
    }  
    delay(100); //per deixar que SD tanqui bé

    //dic TPL5110 que pari
    Serial.println("ara donc senyal de parar");delay(100);
    Serial1.println("ara donc senyal de parar");delay(100);
      digitalWrite(DONEPIN, HIGH);
      delay(1000);//si està en mode 'temp' no hauria d'arribar aquí

}//LOOOP



//////////////////////////////////////////////////////
//FUNCIONS
/////////////////////////////////////////////////////

void nom_fitxer()
{
  int i = 0;
   for (; i < MAX_LOG_FILES; i++)
    {
      memset(logFileName, 0, strlen(logFileName)); // Clear logFileName string
      // Set logFileName to "NOM_XX.dat":
      sprintf(logFileName, "%s%d.%s", LOG_FILE_PREFIX, i, LOG_FILE_SUFFIX_DADES);
      if (!SD.exists(logFileName)) // If a file doesn't exist
      {
        break; // Break out of this loop. We found our index
      }
      else // Otherwise:
      {
  //     Serial.print(logFileName);
  //     Serial.println(" exists"); // Print a debug statement
      }
    }
    //Serial.print(F("Nom del fitxer: "));
    Serial.println(logFileName); // Debug print the file name
    Serial1.println(logFileName); // Debug print the file name
 }
 
 
 int index_fitxer() //cerca index per al nou fitxer
{
  int i = 0;
   for (; i < MAX_LOG_FILES; i++)
    {
      memset(logFileName, 0, strlen(logFileName)); // Clear logFileName string
      // Set logFileName to "NOM_XX.dat":
      sprintf(logFileName, "%s%d.%s", LOG_FILE_PREFIX, i, LOG_FILE_SUFFIX_DADES);
      if (!SD.exists(logFileName)) // If a file doesn't exist
      {
        break; // Break out of this loop. We found our index
      }
      else // Otherwise:
      {
  //     Serial.print(logFileName);
  //     Serial.println(" exists"); // Print a debug statement
      }
    }
    return(i);
    Serial.print(F("index del fitxer: "));
    Serial.println(i); 
    Serial1.print(F("index del fitxer: "));
    Serial1.println(i); 
 }


void posa_hora() {
  int aa;int mm; int dd; int hh; int mn; int sg; 
  int c;
 
  if(Serial){
  Serial.println(F("H posa l'hora. tens 10s:"));
  }
  unsigned long ms=millis();
  while(!Serial.available() && (millis()-ms)<10000){delay(1);} //espero la comanda durant 10"
  while(Serial.available()) {
    c=Serial.read(); 
  }
  if (c=='H'||c=='h'){
  Serial.print(F("aaaa:"));  Serial.flush(); 
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    aa=Serial.parseInt();Serial.println(aa);  }
  Serial.print(F("mm:"));
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    mm=Serial.parseInt();Serial.println(mm);  }
  Serial.print(F("dd:"));
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    dd=Serial.parseInt();Serial.println(dd);  }
  Serial.print(F("hh:"));
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    hh=Serial.parseInt();Serial.println(hh);  }
  Serial.print(F("mn:"));
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    mn=Serial.parseInt();Serial.println(mn);  }
  Serial.print(F("sg:"));
  while(!Serial.available()){delay(1);} //espero la comanda
  while(Serial.available()) {    sg=Serial.parseInt();Serial.println(sg);  }
  rtc.adjust(DateTime(aa, mm, dd, hh, mn, sg));  
  } // de posar a l'hora
  else{}
}
