import React, { useEffect, useState } from 'react';
import { View, Text, ScrollView, StyleSheet, Alert } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { getEvaluation } from '../services/api';
import LoadingOverlay from '../components/LoadingOverlay';
import ChartCard from '../components/ChartCard';

export default function EvaluationScreen({ route }) {
  const { nama } = route.params;
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchEvaluation = async () => {
    const res = await getEvaluation(nama);
    if (!res) {
      Alert.alert('Gagal', 'Data evaluasi tidak dapat dimuat.');
    } else {
      console.log('HASIL EVALUASI ===>', res);
      setData(res);
    }
    setLoading(false);
  };

  useEffect(() => {
    fetchEvaluation();
  }, []);

  if (loading) return <LoadingOverlay text="📊 Memuat evaluasi..." />;

  return (
    <LinearGradient colors={['#3c49fcff', '#c6fafaff']} style={styles.gradient}>
      <ScrollView contentContainerStyle={styles.container}>
        <Text style={styles.heading}>📊 Visualisasi Autentikasi: {nama}</Text>

        <ChartCard title="🧮 Confusion Matrix" base64={data.confusion_matrix_image} />
        <ChartCard title="📈 Precision / Recall / F1-Score" base64={data.metrics_chart} />
        <ChartCard title="🥧 Distribusi Akurasi (Pie Chart)" base64={data.pie_chart} />
        <ChartCard title="🌐 t-SNE Embedding" base64={data.tsne_image} />

        <View style={styles.summary}>
          <Text style={styles.label}>🎯 Akurasi Total:</Text>
          <Text style={styles.value}>
            {data.akurasi !== undefined && !isNaN(data.akurasi)
              ? `${data.akurasi.toFixed(2)}%`
              : 'Tidak tersedia'}
          </Text>
          <Text style={styles.keterangan}>{data.keterangan}</Text>
        </View>
      </ScrollView>
    </LinearGradient>
  );
}

const styles = StyleSheet.create({
  gradient: {
    flex: 1
  },
  container: {
    padding: 16
  },
  heading: {
    fontSize: 22,
    fontWeight: 'bold',
    color: '#fff',
    marginBottom: 16,
    textAlign: 'center'
  },
  summary: {
    backgroundColor: '#ffffffcc',
    padding: 14,
    borderRadius: 10,
    marginTop: 12,
    marginBottom: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 3,
    elevation: 3
  },
  label: {
    fontWeight: 'bold',
    fontSize: 16,
    color: '#111'
  },
  value: {
    fontSize: 18,
    color: '#10b981',
    fontWeight: 'bold',
    marginBottom: 8
  },
  keterangan: {
    fontStyle: 'italic',
    color: '#374151',
    marginTop: 8,
    paddingBottom: 7
  }
});
