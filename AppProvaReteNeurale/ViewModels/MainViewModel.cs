using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Ink;
using AppProvaReteNeurale.Models;
using System.IO;

namespace AppProvaReteNeurale.ViewModels
{
  public class MainViewModel : BaseViewModel
  {
    private StrokeCollection _strokes = new StrokeCollection();
    private string _risultatoPredizione = "Disegna una cifra...";

    // Reti Neurali
    private DeepNeuralNetwork _deepNetwork;
    private SimpleNeuralNetwork _simpleNetwork;

    private string _pathPesi = string.Empty;
    private double _progressValue;
    private string _statoAllenamento = "Pronto per l'allenamento";

    public double ProgressValue
    {
      get => _progressValue;
      set => SetProperty(ref _progressValue, value);
    }
    public string StatoAllenamento
    {
      get => _statoAllenamento;
      set => SetProperty(ref _statoAllenamento, value);
    }
    public StrokeCollection MyStrokes
    {
      get => _strokes;
      set => SetProperty(ref _strokes, value);
    }
    public string RisultatoPredizione
    {
      get => _risultatoPredizione;
      set => SetProperty(ref _risultatoPredizione, value);
    }

    // --- Comandi ---
    public ICommand GestisciClickPulizia { get; }
    public ICommand GestisciClickIndovina { get; }
    public ICommand GestisciClickAllena { get; }

    public Func<byte[]>? RichiediPixelCallback { get; set; }

    public MainViewModel()
    {
      _pathPesi = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Pesi");

      if (!Directory.Exists(_pathPesi))
        Directory.CreateDirectory(_pathPesi);

      // Inizializzazione Rete Profonda (Deep)
      // Architettura: 784 input, due layer nascosti (128, 64), 10 output
      if (File.Exists(Path.Combine(_pathPesi, "architecture.txt")))
      {
        _deepNetwork = new DeepNeuralNetwork(new int[] { 1 }); // Verrà sovrascritta dal caricamento
        _deepNetwork.LoadWeights(_pathPesi);
        RisultatoPredizione = "Cervello profondo caricato!";
      }
      else
      {
        _deepNetwork = new DeepNeuralNetwork(new int[] { 784, 128, 64, 10 });
        RisultatoPredizione = "Rete profonda nuova. Allena per iniziare";
      }

      // Inizializzazione Rete Semplice (Commentata o in secondo piano)
      _simpleNetwork = new SimpleNeuralNetwork();

      GestisciClickPulizia = new RelayCommand(_ => PulisciCanvas());
      GestisciClickIndovina = new RelayCommand(_ => EseguiIndovina());
      GestisciClickAllena = new RelayCommand(_ => Task.Run(() => StartTraining()));
    }

    private void EseguiIndovina()
    {
      // 1. Chiediamo alla View i byte grezzi (28x28)
      byte[]? rawData = RichiediPixelCallback?.Invoke();

      if (rawData != null)
      {
        // 2. Prendiamo gli input normalizzati
        float[] inputNormalizzato = PrepareInputForNeuralNetwork(rawData);

        // 3. Predizione con DEEP NETWORK
        var predizione = _deepNetwork.Predict(inputNormalizzato);

        int valorePredetto = Array.IndexOf(predizione, predizione.Max());
        RisultatoPredizione = $"Hai disegnato il numero {valorePredetto}";
      }
    }

    // Metodo di fallback per la vecchia rete (se necessario)
    private void EseguiIndovinaSemplice(float[] input)
    {
      var predizione = _simpleNetwork.Predict(input);
      int valorePredetto = Array.IndexOf(predizione, predizione.Max());
      RisultatoPredizione = $"[Simple] Hai disegnato il numero {valorePredetto}";
    }

    public float[] PrepareInputForNeuralNetwork(byte[] rawPixels)
    {
      float[] inputs = new float[rawPixels.Length];
      for (int i = 0; i < rawPixels.Length; i++)
      {
        inputs[i] = rawPixels[i] / 255f;
      }
      return inputs;
    }

    private void PulisciCanvas()
    {
      MyStrokes.Clear();
      RisultatoPredizione = "Disegna una cifra...";
    }

    public void StartTraining()
    {
      var trainingData = MnistReader.LoadFromCsv(".\\Csv\\mnist_train.csv"); //Da scaricare i csv perché non si possono portare su github
      int epoche = 5;
      int totaleImmagini = trainingData.Count;
      var rnd = new Random();

      for (int e = 0; e < epoche; e++)
      {
        double erroreTotale = 0;
        int contatore = 0;
        int indovinate = 0;

        // Shuffling
        var shuffledData = trainingData.OrderBy(x => rnd.Next()).ToList();

        foreach (var data in shuffledData)
        {
          // 1. Test "on the fly" (prima dell'allenamento su questo dato)
          var predizione = _deepNetwork.Predict(data.Pixels);
          int cifraPredetta = Array.IndexOf(predizione, predizione.Max());
          if (cifraPredetta == data.Label) indovinate++;

          // 2. Allenamento con RUMORE (Data Augmentation)
          // Applichiamo rumore/shift al 40% delle immagini per rendere la rete robusta
          float[] inputTraining = ApplicaAugmentationPotente(data.Pixels);

          // Accumuliamo l'errore restituito dal metodo Train
          erroreTotale += _deepNetwork.Train(inputTraining, data.Label);

          contatore++;

          // 3. Aggiornamento UI
          if (contatore % 500 == 0)
          {
            double precisioneParziale = (double)indovinate / contatore * 100;
            ProgressValue = (double)contatore / totaleImmagini * 100;
            StatoAllenamento = $"Epoca {e + 1}/{epoche} - Acc: {precisioneParziale:F1}% - Img: {contatore}/{totaleImmagini}";
          }
        }

        // Fine epoca
        double erroreMedio = erroreTotale / totaleImmagini;
        double precisioneFinale = (double)indovinate / totaleImmagini * 100;

        Console.WriteLine($"Epoca {e + 1} - Errore Medio: {erroreMedio:F6} - Precisione: {precisioneFinale:F2}%");

        // Salvataggio pesi dinamico
        _deepNetwork.SaveWeights(_pathPesi);
      }

      StatoAllenamento = "Allenamento Completato! Pesi salvati";
      ProgressValue = 100;
    }

    /// <summary>
    /// Sposta le immagini del dataset per applicare rumore
    /// </summary>
    /// <param name="original"></param>
    /// <returns></returns>
    private float[] ApplicaRumore(float[] original)
    {
      float[] noisy = (float[])original.Clone();
      Random r = new Random();

      // 1. Leggero rumore di intensità (sporcatura pixel)
      for (int i = 0; i < noisy.Length; i++)
      {
        if (r.NextDouble() < 0.02) // 2% di probabilità
          noisy[i] += (float)(r.NextDouble() * 0.1);
      }

      // 2. Spostamento (Shift) casuale di 1 pixel
      int shiftX = r.Next(-1, 2);
      int shiftY = r.Next(-1, 2);

      if (shiftX != 0 || shiftY != 0)
      {
        float[] shifted = new float[784];
        for (int y = 0; y < 28; y++)
        {
          for (int x = 0; x < 28; x++)
          {
            int nX = x + shiftX, nY = y + shiftY;
            if (nX >= 0 && nX < 28 && nY >= 0 && nY < 28)
              shifted[nY * 28 + nX] = noisy[y * 28 + x];
          }
        }
        noisy = shifted;
      }
      return noisy;
    }

    private float[] ApplicaTrasformazioniGeometriche(float[] original)
    {
      float[] result = new float[784];
      Random r = new Random();

      // Parametri casuali
      double angolo = (r.NextDouble() * 10 - 5) * (Math.PI / 180.0); // Tra -5 e +5 gradi
      double zoom = 0.8 + (r.NextDouble() * 0.4); // Tra 80% e 120% della dimensione originale

      int centro = 14; // Centro del quadratino 28x28

      for (int y = 0; y < 28; y++)
      {
        for (int x = 0; x < 28; x++)
        {
          // 1. Centriamo le coordinate rispetto all'origine (0,0)
          double dx = x - centro;
          double dy = y - centro;

          // 2. Applichiamo Scaling e Rotazione inversa (per il campionamento)
          double sourceX = (dx * Math.Cos(angolo) + dy * Math.Sin(angolo)) / zoom + centro;
          double sourceY = (-dx * Math.Sin(angolo) + dy * Math.Cos(angolo)) / zoom + centro;

          // 3. Campionamento (se siamo dentro i bordi)
          int sX = (int)Math.Floor(sourceX);
          int sY = (int)Math.Floor(sourceY);

          if (sX >= 0 && sX < 28 && sY >= 0 && sY < 28)
          {
            result[y * 28 + x] = original[sY * 28 + sX];
          }
        }
      }
      return result;
    }

    private float[] ApplicaDistorsioneElastica(float[] original)
    {
      float[] result = new float[784];
      Random r = new Random();

      // Intensità della distorsione (più alto = più deformato)
      double intensita = 0.5;

      // Creiamo piccoli spostamenti casuali per X e Y
      for (int y = 0; y < 28; y++)
      {
        for (int x = 0; x < 28; x++)
        {
          double offsetX = (r.NextDouble() * 2 - 1) * intensita;
          double offsetY = (r.NextDouble() * 2 - 1) * intensita;

          int srcX = (int)Math.Clamp(x + offsetX, 0, 27);
          int srcY = (int)Math.Clamp(y + offsetY, 0, 27);

          result[y * 28 + x] = original[srcY * 28 + srcX];
        }
      }
      return result;
    }

    private float[] ApplicaAugmentationPotente(float[] original)
    {
      Random r = new Random();
      double chance = r.NextDouble();

      if (chance < 0.2)
        return ApplicaTrasformazioniGeometriche(original); // 20% Rotazione/Zoom
      if (chance < 0.4)
        return ApplicaDistorsioneElastica(original);      // 20% Distorsione
      if (chance < 0.6)
        return ApplicaRumore(original);                   // 20% Lo shift/rumore che avevi già

      return original; // 40% Immagine originale pulita
    }
  }
}