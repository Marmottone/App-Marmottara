using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AppProvaReteNeurale.Models
{
  public class MnistReader
  {
    public static List<MnistImage> LoadFromCsv(string filePath)
    {
      var data = new List<MnistImage>();

      // Leggiamo tutte le righe del file
      Console.WriteLine("Inizio lettura CSV...");
      var lines = File.ReadAllLines(filePath);

      foreach (var line in lines)
      {
        // Dividiamo la riga per virgola
        var values = line.Split(',');
        if (values.Length < 785) continue; // Salta righe malformate

        // Il primo valore è la Label (la cifra corretta)
        byte label = byte.Parse(values[0]);

        // Gli altri 784 sono i pixel
        float[] pixels = new float[784];
        for (int i = 0; i < 784; i++)
        {
          // Normalizzazione immediata tra 0.0 e 1.0
          pixels[i] = float.Parse(values[i + 1]) / 255f;
        }

        data.Add(new MnistImage { Label = label, Pixels = pixels });
      }

      Console.WriteLine("Fine lettura CSV...");
      return data;
    }
  }
}
