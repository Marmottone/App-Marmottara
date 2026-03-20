using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AppProvaReteNeurale.Models
{
  public class MnistImage
  {
    public float[] Pixels { get; set; }
    public byte Label { get; set; }
  }
}
