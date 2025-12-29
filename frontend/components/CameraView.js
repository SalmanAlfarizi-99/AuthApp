// // components/CameraView.js
// import React, { useState, useEffect, useRef } from 'react';
// import { View, Text, TouchableOpacity, StyleSheet } from 'react-native';
// import { Camera } from 'expo-camera';

// export default function CameraView({ onCapture }) {
//   const [hasPermission, setHasPermission] = useState(null);
//   const [cameraType, setCameraType] = useState(Camera.Constants.Type.front); // default front
//   const cameraRef = useRef(null);

//   useEffect(() => {
//     (async () => {
//       const { status } = await Camera.requestCameraPermissionsAsync();
//       setHasPermission(status === 'granted');
//     })();
//   }, []);

//   const takePicture = async () => {
//     if (cameraRef.current) {
//       const photo = await cameraRef.current.takePictureAsync({ quality: 0.6 });
//       onCapture(photo); // kirim ke parent
//     }
//   };

//   const switchCamera = () => {
//     setCameraType(prev =>
//       prev === Camera.Constants.Type.front
//         ? Camera.Constants.Type.back
//         : Camera.Constants.Type.front
//     );
//   };

//   if (hasPermission === null) {
//     return <View><Text>Meminta izin kamera...</Text></View>;
//   }

//   if (hasPermission === false) {
//     return <View><Text>Akses kamera ditolak</Text></View>;
//   }

//   return (
//     <View style={styles.container}>
//       <Camera style={styles.camera} type={cameraType} ref={cameraRef} />
//       <View style={styles.controls}>
//         <TouchableOpacity style={styles.button} onPress={switchCamera}>
//           <Text style={styles.buttonText}>Ganti Kamera</Text>
//         </TouchableOpacity>
//         <TouchableOpacity style={styles.button} onPress={takePicture}>
//           <Text style={styles.buttonText}>Ambil Foto</Text>
//         </TouchableOpacity>
//       </View>
//     </View>
//   );
// }

// const styles = StyleSheet.create({
//   container: {
//     flex: 1,
//   },
//   camera: {
//     flex: 1,
//   },
//   controls: {
//     position: 'absolute',
//     bottom: 40,
//     flexDirection: 'row',
//     justifyContent: 'space-evenly',
//     width: '100%',
//   },
//   button: {
//     backgroundColor: '#1e3a8a',
//     padding: 12,
//     borderRadius: 8,
//   },
//   buttonText: {
//     color: '#fff',
//   },
// });
