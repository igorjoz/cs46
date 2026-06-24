using Microsoft.ML;
using Microsoft.ML.Data;

public class MovieData
{
    [LoadColumn(0)]
    public string Tytul { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Gatunek { get; set; } = string.Empty;

    [LoadColumn(2)]
    public bool Lubiany { get; set; }
}

public class MoviePrediction
{
    [ColumnName("PredictedLabel")]
    public bool Prediction { get; set; }

    public float Score { get; set; }
}

class Program
{
    static void Main(string[] args)
    {
        // 1) Tworzymy kontekst ML
        MLContext mlContext = new MLContext();

        // 2) Wczytanie danych
        string dataPath = "filmy.csv";

        IDataView dataView = mlContext.Data.LoadFromTextFile<MovieData>(
            path: dataPath,
            hasHeader: true,
            separatorChar: ',');

        // 3) Tworzymy pipeline:
        // - OneHotEncoding dla kolumny "Gatunek"
        // - Concatenate do stworzenia wektora cech "Features"
        // - Trener binarnej klasyfikacji: SdcaLogisticRegression
        var pipeline = mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "GatunekEncoded",
                inputColumnName: "Gatunek")
            .Append(mlContext.Transforms.Concatenate(
                "Features",
                "GatunekEncoded"))
            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(MovieData.Lubiany),
                featureColumnName: "Features"));

        // 4) Trening modelu
        var model = pipeline.Fit(dataView);

        // 5) Zapisywanie modelu do pliku
        mlContext.Model.Save(model, dataView.Schema, "ModelFilmy.zip");

        Console.WriteLine("Model wytrenowany!");

        // 6) Tworzymy silnik predykcji
        var predEngine = mlContext.Model.CreatePredictionEngine<MovieData, MoviePrediction>(model);

        // 7) Przykładowy nowy film
        var nowyFilm = new MovieData
        {
            Tytul = "Testowy Horror",
            Gatunek = "Horror"
        };

        // 8) Wywołujemy predykcję
        var wynik = predEngine.Predict(nowyFilm);

        // 9) Wyświetlamy wynik
        Console.WriteLine($"Czy film '{nowyFilm.Tytul}' będzie lubiany? {wynik.Prediction} (Score: {wynik.Score})");
    }
}