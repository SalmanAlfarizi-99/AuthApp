import React, { useEffect, useState } from 'react';
import { View, Text, FlatList, StyleSheet, TouchableOpacity } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { getLogs, deleteLog, getLogsCsvUrl } from '../services/api';
import { Alert } from 'react-native';
import * as FileSystem from 'expo-file-system';
import * as Sharing from 'expo-sharing';

export default function ReportScreen({ navigation }) {
  const [logs, setLogs] = useState([]);

  useEffect(() => {
    const fetchLogs = async () => {
      const data = await getLogs();
      if (Array.isArray(data)) {
        setLogs(data);
      }
    };
    fetchLogs();
  }, []);

 const handleDelete = async (timestamp) => {
  Alert.alert(
    "Konfirmasi Hapus",
    "Apakah Anda yakin ingin menghapus log ini?",
    [
      {
        text: "Batal",
        style: "cancel",
      },
      {
        text: "Hapus",
        style: "destructive",
        onPress: async () => {
          const result = await deleteLog(timestamp);
          if (result.status === 'success') {
            setLogs((prev) => prev.filter((log) => log.waktu !== timestamp));
          } else {
            alert(result.message || 'Gagal menghapus log');
          }
        },
      },
    ]
  );
};


  const handleDownloadLogs = async () => {
  try {
    const url = getLogsCsvUrl();
    const fileUri = `${FileSystem.documentDirectory}logs_${Date.now()}.csv`;

    const { uri, status } = await FileSystem.downloadAsync(url, fileUri);

    if (status !== 200) {
      Alert.alert('Gagal', 'Gagal mengunduh file log.');
      return;
    }

    if (await Sharing.isAvailableAsync()) {
      await Sharing.shareAsync(uri);
    } else {
      Alert.alert('Berhasil', `File tersimpan di:\n${uri}`);
    }
  } catch (e) {
    Alert.alert('Gagal', 'Terjadi kesalahan saat mengunduh log.');
    console.log(e);
  }
};


  const renderItem = ({ item }) => (
    <View style={styles.logCard}>
      <Text style={styles.logTitle}>👤 User: {item.nama || 'Tidak diketahui'}</Text>
      <Text style={styles.logDetail}>🕓 Waktu: {item.waktu}</Text>
      <Text style={styles.logDetail}>🎯 Akurasi: {item.akurasi}</Text>
      <View style={styles.actionRow}>
      <Text
        style={[
          styles.logStatus,
          item.status?.toLowerCase() === 'success' || item.status?.toLowerCase() === 'valid'
            ? styles.statusSuccess
            : styles.statusFail
        ]}>
        {item.status}
      </Text>
      <TouchableOpacity
          style={styles.deleteButton}
          onPress={() => handleDelete(item.waktu)}>
          <Text style={styles.deleteText}>delete log</Text>
      </TouchableOpacity>
      </View>
    </View>
  );

  return (
  <LinearGradient colors={['#3c49fcff', '#c6fafaff']} style={styles.gradient}>
    <View style={styles.container}>

      {/* Baris aksi: Unduh Log & Logout */}
      <View style={styles.actionRow}>
        <TouchableOpacity style={styles.downloadButton} onPress={handleDownloadLogs}>
          <Text style={styles.actionText}> Unduh Log</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.logoutButton}
          onPress={() => navigation.replace('Login')}
        >
          <Text style={styles.actionText}>Logout</Text>
        </TouchableOpacity>
      </View>

      <Text style={styles.title}>📋 Daftar Seluruh Laporan</Text>

      <FlatList
          data={logs}
          keyExtractor={(item, index) => index.toString()}
          renderItem={renderItem}
          contentContainerStyle={styles.listContainer}
          ListEmptyComponent={
            <Text style={styles.emptyText}>Belum ada laporan yang tersimpan.</Text>
          }
        />
    </View>
  </LinearGradient>
);

}

const styles = StyleSheet.create({
  gradient: {
    flex: 1,
  },
  container: {
    flex: 1,
    padding: 20,
  },
  title: {
    fontSize: 20,
    fontWeight: 'bold',
    color: '#fff',
    marginBottom: 15,
    textAlign: 'center',
  },
  listContainer: {
    paddingBottom: 20,
  },
  logCard: {
    backgroundColor: '#ffffffcc',
    borderRadius: 10,
    padding: 15,
    marginBottom: 12,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 3,
    elevation: 3,
  },
  logTitle: {
    fontSize: 18,
    fontWeight: 'bold',
    color: '#111',
  },
  logDetail: {
    fontSize: 14,
    color: '#333',
    marginTop: 3,
  },
  actionRow: {
    flexDirection: 'row',
    justifyContent: 'flex-start',
    gap: 1,
    marginBottom: 10,
    marginTop: 15,
  },
  downloadButton: {
    flex: 1,
    backgroundColor: '#10b981',
    paddingVertical: 10,
    borderRadius: 8,
    alignItems: 'center',
    elevation: 3,
    marginEnd: 30,
  },
  logoutButton: {
    flex: 1,
    backgroundColor: '#dc2626',
    paddingVertical: 10,
    borderRadius: 8,
    alignItems: 'center',
    elevation: 3,
  },
  logoutText: {
    color: '#fff',
    fontSize: 14,
    fontWeight: 'bold',
  }, 
  actionText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: 'bold',
  },
  deleteButton: {
    backgroundColor: '#d61c1cff',
    paddingVertical: 7,
    paddingHorizontal: 12,
    borderRadius: 6,
    
  },
  deleteText: {
    color: '#fff',
    fontWeight: 'bold',
    fontSize: 14,
  },
  logStatus: {
    fontSize: 14,
    fontWeight: 'bold',
    paddingVertical: 7,
    paddingHorizontal: 12,
    borderRadius: 100,
    marginRight: 8,
  },
  statusSuccess: {
    backgroundColor: '#10b981',
    color: '#fff',
  },
  statusFail: {
    backgroundColor: '#dc2626',
    color: '#fff',
  },

  emptyText: {
    textAlign: 'center',
    marginTop: 30,
    color: '#fff',
    fontStyle: 'italic',
  },
});
