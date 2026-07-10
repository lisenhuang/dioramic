//
//  apple_3dApp.swift
//  apple-3d
//
//  Created by Eason Smith on 10/07/2026.
//

import SwiftUI

@main
struct apple_3dApp: App {
    @State private var app = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(app)
                .preferredColorScheme(.dark)
        }
    }
}
