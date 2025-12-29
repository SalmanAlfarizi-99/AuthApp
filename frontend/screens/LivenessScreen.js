import React, { useState, useEffect } from 'react';
import { View, Text, Image, StyleSheet, Alert, TouchableOpacity } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { LinearGradient } from 'expo-linear-gradient';
import LoadingOverlay from '../components/LoadingOverlay';
import { recognizeFace, saveLog } from '../services/api';

export default function LivenessScreen({ navigation }) {
  const [image, setImage] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [lastLog, setLastLog] = useState(null);

  const pickImage = async () => {
    setLastLog(null);
    let permission = await ImagePicker.requestCameraPermissionsAsync();
    if (!permission.granted) {
      Alert.alert('Izin ditolak', 'Akses kamera diperlukan.');
      return;
    }
    let result = await ImagePicker.launchCameraAsync({
      allowsEditing: true,
      quality: 0.8,
      cameraType: ImagePicker.CameraType.front,
      base64: true,
    });
    if (!result.canceled && result.assets.length > 0) {
      const photo = result.assets[0];
      setImage(photo);
      handleRecognition(photo);
    }
  };

  useEffect(() => {
    if (!image) {
      pickImage();
    }
  }, []);

  const handleRecognition = async (pickedImage) => {
    setLoading(true);
    try {
      const response = await recognizeFace(pickedImage);
      setResult(response);
      if (response.status === 'success') {
      setResult(response);
      Alert.alert(
        "Autentikasi Berhasil",
        `Data dinyatakan valid., ${response?.nama || response?.label}`,
        [{ text: "Lanjut", onPress: () => console.log("Lanjut proses") }]
      );
    } else {
      setResult(null); // kosongkan data agar akurasi tidak tampil
      setLastLog(null);
      Alert.alert(
        "Gagal",
        "Autentikasi gagal. Wajah tidak dikenali, silakan coba lagi.",
        [
          {
            text: "Ulangi",
            onPress: () => {
              setImage(null);
              setLoading(false);
              pickImage();
            }
          }
        ]
      );
    }
    } catch (error) {
      Alert.alert('Gagal', 'Gagal mengenali wajah.');
      console.error(error);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveLog = async () => {
    if (!result || result.status !== 'success') {
      Alert.alert('Tidak Valid', 'Hasil pengenalan tidak valid untuk disimpan.');
      return;
    }
    const logData = {
      nama: result.nama || result.label || 'Tidak diketahui',
      waktu: new Date().toLocaleString('id-ID'),
      akurasi: result.akurasi || `${(result.confidence * 100).toFixed(2)}%`,
      status: result.status,
    };
    const response = await saveLog(logData);
    if (response && response.status === 'success') {
      Alert.alert('Berhasil', 'Log berhasil disimpan');
      setLastLog(logData);
    } else {
      Alert.alert('Gagal', 'Gagal menyimpan log.');
    }
  };

  const handleReset = () => {
    Alert.alert(
      "Ulangi?",
      "Apakah Anda ingin mengambil gambar ulang?",
      [
        { text: "Batal", style: "cancel" },
        {
          text: "Ya",
          onPress: () => {
            setImage(null);
            setResult(null);
            setLoading(false);
            setLastLog(null);
            pickImage();
          }
        }
      ]
    );
  };

  return (
    <LinearGradient colors={['#3c49fcff', '#c6fafaff']} style={styles.gradient}>
      <View style={styles.container}>
        {loading && <LoadingOverlay text="Mendeteksi wajah..." />}

        {image && (
          <>
            <Image source={{ uri: image.uri }} style={styles.image} />
            {result && (
              <>
                <Text style={styles.result}>👤 Nama: {result.nama || result.label}</Text>
                <Text style={styles.result}>🎯 Akurasi: {result.akurasi || `${(result.confidence * 100).toFixed(2)}%`}</Text>
                <Text style={styles.result}>
                {result.status?.toLowerCase() === 'success' || result.status?.toLowerCase() === 'success'
                  ? '✅ Status: ' + result.status
                  : '❌ Status: ' + result.status}
              </Text>
                <Text style={styles.result}>🕒 Waktu: {result.waktu || new Date().toLocaleString('id-ID')}</Text>

                <View style={styles.buttonRow}>
                  <TouchableOpacity style={styles.button} onPress={handleSaveLog}>
                    <Text style={styles.buttonText}>💾 Simpan Laporan</Text>
                  </TouchableOpacity>
                  {result.status === 'success' && (
                    <TouchableOpacity
                      style={[styles.button, { backgroundColor: '#2563eb' }]}
                      onPress={() =>
                        navigation.navigate('Evaluation', { nama: result.nama || result.label })
                      }
                    >
                      <Text style={styles.buttonText}>📊 Lihat Visualisasi</Text>
                    </TouchableOpacity>
                  )}
                </View>

                <TouchableOpacity style={[styles.buttonFull, styles.buttonDanger]} onPress={handleReset}>
                  <Text style={styles.buttonText}>🔁 Memulai Ulang</Text>
                </TouchableOpacity>
              </>
            )}
          </>
        )}

        {lastLog && (
          <View style={styles.lastLogContainer}>
            <Text style={styles.lastLogTitle}>Laporan Terakhir:</Text>
            <Text>Nama: {lastLog.nama}</Text>
            <Text>Waktu: {lastLog.waktu}</Text>
            <Text>Akurasi: {lastLog.akurasi}</Text>
            <Text>Status: {lastLog.status}</Text>
          </View>
        )}
      </View>
    </LinearGradient>
  );
}

const styles = StyleSheet.create({
  gradient: {
    flex: 1
  },
  container: {
    flex: 1,
    padding: 20,
    alignItems: 'center',
    justifyContent: 'center',
  },
  image: {
    width: 250,
    height: 250,
    marginVertical: 20,
    borderRadius: 8,
    borderWidth: 3,
    borderColor: '#fff'
  },
  result: {
    fontSize: 18,
    marginBottom: 5,
    color: '#111',
    fontWeight: 'bold'
  },
  buttonRow: {
    flexDirection: 'row',
    marginTop: 15,
    justifyContent: 'space-between',
    width: '100%'
  },
  button: {
    flex: 1,
    marginHorizontal: 5,
    padding: 12,
    backgroundColor: '#10b981',
    borderRadius: 8,
    alignItems: 'center'
  },
  buttonText: {
    color: '#fff',
    fontWeight: 'bold'
  },
  lastLogContainer: {
    marginTop: 30,
    padding: 15,
    backgroundColor: '#ffffffcc',
    borderRadius: 8,
    width: '100%'
  },
  lastLogTitle: {
    fontWeight: 'bold',
    marginBottom: 10,
    fontSize: 16,
  },
  buttonFull: {
    width: '100%',
    padding: 12,
    borderRadius: 8,
    alignItems: 'center',
    marginTop: 10
  },
  buttonDanger: {
    backgroundColor: '#d61c1cff'
  }
});
